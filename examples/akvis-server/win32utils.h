#pragma once

#ifndef _WIN32

extern bool dummy_win32utils_cpp;

#else  // _WIN32

#include <optional>
#include <string>

#define WIN32_LEAN_AND_MEAN
#include <Windows.h>

std::optional<std::wstring> win32_get_registry_wstring(HKEY hive, const wchar_t* key, const wchar_t* name);
std::optional<int> win32_get_registry_int(HKEY hive, const wchar_t* key, const wchar_t* name);
std::optional<bool> win32_get_registry_bool(HKEY hive, const wchar_t* key, const wchar_t* name);
std::optional<double> win32_get_registry_double(HKEY hive, const wchar_t* key, const wchar_t* name);
std::optional<std::wstring> win32_get_hklm_wstring(const wchar_t* key, const wchar_t* name);
std::optional<int> win32_get_hklm_int(const wchar_t* key, const wchar_t* name);
std::optional<double> win32_get_hklm_double(const wchar_t* key, const wchar_t* name);
std::optional<bool> win32_get_hklm_bool(const wchar_t* key, const wchar_t* name);
std::optional<std::string> win32_get_hklm_string(const wchar_t* key, const wchar_t* name);

#endif  // _WIN32
