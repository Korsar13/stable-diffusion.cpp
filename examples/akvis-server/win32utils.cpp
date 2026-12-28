#ifndef _WIN32

bool dummy_win32utils_cpp;

#else  // _WIN32

#include <charconv>
#include <stdexcept>

#include "win32utils.h"

namespace {

// Local copy: examples/common no longer exports utf16_to_utf8.
std::string utf16_to_utf8(const std::wstring& wstr) {
    if (wstr.empty()) {
        return {};
    }
    int size = WideCharToMultiByte(CP_UTF8, 0, wstr.data(), (int)wstr.size(), nullptr, 0, nullptr, nullptr);
    if (size <= 0) {
        return {};
    }
    std::string result(size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr.data(), (int)wstr.size(), result.data(), size, nullptr, nullptr);
    return result;
}

}  // namespace

std::optional<std::wstring> win32_get_registry_wstring(HKEY hive, const wchar_t* key, const wchar_t* name) {
    using result_t = std::optional<std::wstring>;

    HKEY hkey = nullptr;
    long res  = RegOpenKeyExW(hive, key, 0, KEY_READ | KEY_WOW64_64KEY, &hkey);
    if (res != ERROR_SUCCESS || !hkey) {
        return {};
    }

    bool ok = false;
    std::wstring result;
    DWORD sz = 0;
    DWORD vt;
    res = RegQueryValueExW(hkey, name, nullptr, &vt, nullptr, &sz);
    if (res == ERROR_SUCCESS && vt == REG_SZ) {
        result.resize(sz / sizeof(wchar_t));
        res = RegQueryValueExW(hkey, name, nullptr, &vt, (LPBYTE)result.data(), &sz);
        if (res == ERROR_SUCCESS) {
            ok = true;
            if (!result.empty() && result.back() == wchar_t{0}) {
                result.pop_back();
            }
        }
    }
    RegCloseKey(hkey);
    return ok ? result_t{result} : result_t{};
}

std::optional<int> win32_get_registry_int(HKEY hive, const wchar_t* key, const wchar_t* name) {
    using result_t = std::optional<int>;

    HKEY hkey = nullptr;
    long res  = RegOpenKeyExW(hive, key, 0, KEY_READ | KEY_WOW64_64KEY, &hkey);
    if (res != ERROR_SUCCESS || !hkey) {
        return {};
    }

    DWORD result;
    DWORD sz = sizeof(result);
    DWORD vt;
    res = RegQueryValueExW(hkey, name, nullptr, &vt, (LPBYTE)&result, &sz);
    RegCloseKey(hkey);
    return (res == ERROR_SUCCESS && vt == REG_DWORD) ? result_t{result} : result_t{};
}

std::optional<bool> win32_get_registry_bool(HKEY hive, const wchar_t* key, const wchar_t* name) {
    using result_t = std::optional<bool>;

    HKEY hkey = nullptr;
    long res  = RegOpenKeyExW(hive, key, 0, KEY_READ | KEY_WOW64_64KEY, &hkey);
    if (res != ERROR_SUCCESS || !hkey) {
        return {};
    }

    bool ok     = false;
    bool result = false;
    DWORD sz    = 0;
    DWORD vt;
    res = RegQueryValueExW(hkey, name, nullptr, &vt, nullptr, &sz);
    if (res == ERROR_SUCCESS) {
        if (vt == REG_DWORD) {
            DWORD val;
            sz  = sizeof(val);
            res = RegQueryValueExW(hkey, name, nullptr, &vt, (LPBYTE)&val, &sz);
            if (res == ERROR_SUCCESS) {
                result = val != 0;
                ok     = true;
            }
        } else if (vt == REG_SZ && sz > 0) {
            std::wstring val;
            val.resize(sz / sizeof(wchar_t));
            res = RegQueryValueExW(hkey, name, nullptr, &vt, (LPBYTE)val.data(), &sz);
            if (res == ERROR_SUCCESS) {
                switch (val.front()) {
                    case L'y':
                    case L'Y':
                    case L'T':
                    case L't':
                    case L'1':
                        result = true;
                        ok     = true;
                        break;
                    case L'n':
                    case L'N':
                    case L'f':
                    case L'F':
                    case L'0':
                        result = false;
                        ok     = true;
                        break;
                    default:
                        break;
                }
            }
        }
    }
    RegCloseKey(hkey);
    return ok ? result_t{result} : result_t{};
}

std::optional<double> win32_get_registry_double(HKEY hive, const wchar_t* key, const wchar_t* name) {
    using result_t = std::optional<double>;

    auto r = win32_get_registry_wstring(hive, key, name);
    if (!r.has_value()) {
        return {};
    }

    std::wstring w = std::move(r).value();
    std::string s;
    s.resize(w.size());
    for (int i = 0, n = (int)w.size(); i < n; ++i) {
        s[i] = (char)w[i];
    }
    double val     = 0;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{}) {
        return {};
    }

    return val;
}

std::optional<std::wstring> win32_get_hklm_wstring(const wchar_t* key, const wchar_t* name) {
    return win32_get_registry_wstring(HKEY_LOCAL_MACHINE, key, name);
}

std::optional<int> win32_get_hklm_int(const wchar_t* key, const wchar_t* name) {
    return win32_get_registry_int(HKEY_LOCAL_MACHINE, key, name);
}

std::optional<double> win32_get_hklm_double(const wchar_t* key, const wchar_t* name) {
    return win32_get_registry_double(HKEY_LOCAL_MACHINE, key, name);
}

std::optional<bool> win32_get_hklm_bool(const wchar_t* key, const wchar_t* name) {
    return win32_get_registry_bool(HKEY_LOCAL_MACHINE, key, name);
}

std::optional<std::string> win32_get_hklm_string(const wchar_t* key, const wchar_t* name) {
    if (auto r = win32_get_hklm_wstring(key, name); r.has_value()) {
        return utf16_to_utf8(r.value());
    }
    return {};
}

#endif  // _WIN32
