/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "file_utils.h"

#include <cerrno>
#include <climits>
#include <fcntl.h>

#include "kb_log.h"
#include "kb_common.h"
#include "system_utils.h"

namespace RuntimeKb {
template <typename T>
Status FileUtils::OpenWithSafePermission(T& filestream, const std::string& filename, std::ios_base::openmode mode)
{
    RTKB_CHECK(filename.empty() || filename.size() >= PATH_MAX, CANNKB_LOGE("Invalid filename"), return FAILED);
    char resolved_path[PATH_MAX] = {0x00};
    std::string open_path = filename;
    if (realpath(filename.c_str(), resolved_path) != nullptr) {
        open_path = resolved_path;
    } else if (errno != ENOENT) {
        CANNKB_LOGE("Real path file failed: %s", filename.c_str());
        return FAILED;
    }
    int fd = open(open_path.c_str(), O_RDWR | O_CREAT, kSafePermission);
    if (fd < 0) {
        CANNKB_LOGE("Open file: %s failed", filename.c_str());
        return FAILED;
    }
    close(fd);

    filestream.open(open_path, mode);

    if (!filestream.good()) {
        CANNKB_LOGW("Open file: %s failed", filename.c_str());
        return FAILED;
    }
    return SUCCESS;
}

bool FileUtils::IsFileAccessedWithSafePermission(const std::string& filepath)
{
    RTKB_CHECK(filepath.empty() || filepath.size() >= PATH_MAX, CANNKB_LOGE("Invalid filepath"), return false);
    int fd = FileUtils::Open(filepath, O_RDWR, kSafePermission);
    if (fd < 0) {
        return false;
    }
    close(fd);
    return true;
}

bool FileUtils::IsFileExist(const std::string& path)
{
    if (access(path.c_str(), F_OK) != 0) {
        return false;
    }
    return true;
}

int32_t FileUtils::Open(const std::string& path, const int32_t flags, const mode_t mode)
{
    RTKB_CHECK(path.empty(), CANNKB_LOGE("Path %s is empty.", path.c_str()), return -1);
    auto fd = open(path.c_str(), flags, mode);
    return fd;
}

template Status FileUtils::OpenWithSafePermission(std::fstream&, const std::string&, std::ios_base::openmode);
template Status FileUtils::OpenWithSafePermission(std::ofstream&, const std::string&, std::ios_base::openmode);
} // namespace RuntimeKb
