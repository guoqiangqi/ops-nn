/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_ut_data_helper.h"
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <filesystem>

namespace kernel_ut {

std::string GetRepoRootDir()
{
    const char* envRoot = std::getenv("OPS_NN_ROOT");
    if (envRoot != nullptr && strlen(envRoot) > 0) {
        return std::string(envRoot);
    }

    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        OP_LOGE("KernelUTHelper", "Failed to get current working directory");
        return "./";
    }

    std::string currentPath(cwd);

    while (!currentPath.empty()) {
        std::string cmakeFile = currentPath + "/CMakeLists.txt";
        std::string readmeFile = currentPath + "/README.md";

        struct stat cmakeStat, readmeStat;
        bool cmakeExists = (stat(cmakeFile.c_str(), &cmakeStat) == 0);
        bool readmeExists = (stat(readmeFile.c_str(), &readmeStat) == 0);

        if (cmakeExists && readmeExists) {
            OP_LOGI("KernelUTHelper", "Found repository root at: %s", currentPath.c_str());
            return currentPath;
        }

        size_t lastSlash = currentPath.find_last_of('/');
        if (lastSlash == std::string::npos || lastSlash == 0) {
            break;
        }

        currentPath = currentPath.substr(0, lastSlash);
        if (currentPath.empty()) {
            currentPath = "/";
        }
    }

    OP_LOGE("KernelUTHelper", "Failed to find repository root directory, using current path");
    return std::string(cwd);
}

std::string GetTestWorkDir()
{
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        OP_LOGE("KernelUTHelper", "Failed to get current working directory");
        return "./";
    }
    return std::string(cwd);
}

bool DirectoryExists(const std::string& dirPath)
{
    struct stat buf;
    if (stat(dirPath.c_str(), &buf) != 0) {
        return false;
    }
    return S_ISDIR(buf.st_mode);
}

bool CopyDirectory(const std::string& srcDir, const std::string& destDir)
{
    try {
        if (!std::filesystem::exists(srcDir)) {
            OP_LOGE("KernelUTHelper", "Source directory does not exist: %s", srcDir.c_str());
            return false;
        }

        if (std::filesystem::exists(destDir)) {
            std::filesystem::remove_all(destDir);
        }

        std::filesystem::copy(
            srcDir, destDir,
            std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);

        OP_LOGI("KernelUTHelper", "Copied directory: %s -> %s", srcDir.c_str(), destDir.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE(
            "KernelUTHelper", "CopyDirectory failed: %s -> %s, error: %s", srcDir.c_str(), destDir.c_str(), e.what());
        return false;
    }
}

bool SetDirectoryPermissions(const std::string& dirPath)
{
    try {
        std::filesystem::permissions(
            dirPath, std::filesystem::perms::owner_all | std::filesystem::perms::group_read |
                         std::filesystem::perms::group_exec | std::filesystem::perms::others_read |
                         std::filesystem::perms::others_exec);

        OP_LOGI("KernelUTHelper", "Set permissions for directory: %s", dirPath.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTHelper", "SetDirectoryPermissions failed for %s: %s", dirPath.c_str(), e.what());
        return false;
    }
}

bool CleanGeneratedBinFiles(const std::string& dirPath)
{
    try {
        if (!std::filesystem::exists(dirPath)) {
            OP_LOGI("KernelUTHelper", "Directory does not exist, skip cleaning: %s", dirPath.c_str());
            return true;
        }

        int cleanedCount = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dirPath)) {
            if (entry.is_regular_file() && entry.path().extension() == ".bin") {
                std::filesystem::remove(entry.path());
                cleanedCount++;
            }
        }

        OP_LOGI("KernelUTHelper", "Cleaned %d .bin files in directory: %s", cleanedCount, dirPath.c_str());
        return true;
    } catch (const std::filesystem::filesystem_error& e) {
        OP_LOGE("KernelUTHelper", "CleanGeneratedBinFiles failed for %s: %s", dirPath.c_str(), e.what());
        return false;
    }
}

std::string BuildLocalDataPath(const std::string& localDirName)
{
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) == nullptr) {
        OP_LOGE("KernelUTHelper", "Failed to get current working directory");
        return "./" + localDirName;
    }
    return std::string(cwd) + "/" + localDirName;
}

bool PrepareTestDataDir(const std::string& dataDirRelPath, const std::string& localName)
{
    std::string repoRoot = GetRepoRootDir();
    std::string srcDir = repoRoot + "/" + dataDirRelPath;

    std::string targetName = localName;
    if (targetName.empty()) {
        size_t lastSlash = dataDirRelPath.find_last_of('/');
        if (lastSlash != std::string::npos && lastSlash + 1 < dataDirRelPath.size()) {
            targetName = dataDirRelPath.substr(lastSlash + 1);
        } else {
            targetName = dataDirRelPath;
        }
    }

    std::string destDir = BuildLocalDataPath(targetName);

    if (!DirectoryExists(srcDir)) {
        OP_LOGE("KernelUTHelper", "Test data directory does not exist: %s", srcDir.c_str());
        return false;
    }

    if (!CopyDirectory(srcDir, destDir)) {
        return false;
    }

    if (!SetDirectoryPermissions(destDir)) {
        return false;
    }

    return true;
}

bool SetupTestEnvironment(const std::string& dataDirRelPath, const std::string& localName)
{
    OP_LOGI("KernelUTHelper", "Setting up test environment for: %s", dataDirRelPath.c_str());

    std::string targetName = localName;
    if (targetName.empty()) {
        size_t lastSlash = dataDirRelPath.find_last_of('/');
        if (lastSlash != std::string::npos && lastSlash + 1 < dataDirRelPath.size()) {
            targetName = dataDirRelPath.substr(lastSlash + 1);
        } else {
            targetName = dataDirRelPath;
        }
    }

    if (!PrepareTestDataDir(dataDirRelPath, targetName)) {
        OP_LOGE("KernelUTHelper", "Failed to prepare test data directory");
        return false;
    }

    std::string localDataDir = BuildLocalDataPath(targetName);
    if (!CleanGeneratedBinFiles(localDataDir)) {
        OP_LOGE("KernelUTHelper", "Failed to clean generated bin files");
        return false;
    }

    OP_LOGI("KernelUTHelper", "Test environment setup complete: %s", localDataDir.c_str());
    return true;
}

} // namespace kernel_ut