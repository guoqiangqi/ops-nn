/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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

/*!
 * \file op_util.h
 * \brief
 */

#ifndef CANN_OPS_BUILT_IN_OP_UTIL_H_
#define CANN_OPS_BUILT_IN_OP_UTIL_H_

#include <memory>
#include <utility>
#include <type_traits>

#include "error_util.h"
#include "runtime/shape.h"
#include "runtime/tensor.h"

namespace ops {

/*
 * @brief: get datatype string from enum
 * @param [in] type: enum datatype
 * @return string: datatype string
 */
std::string ToString(const ge::DataType& type);

/*
 * @brief: get format string from enum
 * @param [in] format: enum format
 * @return string: format string
 */
std::string ToString(const ge::Format& format);

/*
 * @brief: get shape string from gert::Shape, for debug
 * @param [in] shape: reference of gert::Shape
 * @return string: shape string
 */
std::string ToString(const gert::Shape& shape);

/*
 * @brief: get shape string from gert::Shape, for debug
 * @param [in] shape: ptr of gert::Shape
 * @return string: shape string
 */
std::string ToString(const gert::Shape* shape);

std::string ToString(const std::vector<int64_t>& shape);
std::string ToString(const std::vector<gert::Shape>& shapes);

/*
 * @brief: trans the gert::Shape to vector<int64_t>
 * @param [in] format: gert::Shape
 * @return vector<int64_t>: the vector shape
 */
std::vector<int64_t> ToVector(const gert::Shape& shape);

/*
 * @brief: trans the gert::TypedContinuousVector<T> to vector<T>
 * @param [in] vec: reference of gert::TypedContinuousVector<T>
 * @return vector<T>: the vector of T
 */
template <typename T>
std::vector<T> ToVector(const gert::TypedContinuousVector<T>& vec) {
  size_t vec_size = vec.GetSize();
  std::vector<T> vec_t(vec_size, 0);

  for (size_t i = 0; i < vec_size; i++) {
    vec_t[i] = *(vec.GetData() + i);
  }
  return vec_t;
}

/*
 * @brief: get TypedContinuousVector string from gert::TypedContinuousVector&, for debug
 * @param [in] vec: reference of gert::TypedContinuousVector<T>
 * @return string: TypedContinuousVector string
 */
template <typename T>
std::string ToString(const gert::TypedContinuousVector<T>& vec) {
  return DebugString(ToVector(vec));
}

/*
 * @brief: get TypedContinuousVector string from gert::TypedContinuousVector*, for debug
 * @param [in] vec: ptr of gert::TypedContinuousVector<T>
 * @return string: TypedContinuousVector string
 */
template <typename T>
std::string ToString(const gert::TypedContinuousVector<T>* vec) {
  return DebugString(ToVector(*vec));
}

/*
 * @brief: trans the const buffer to string
 * @param [in] value: const T*
 * @param [in] size: size_t
 * @return string
 */
template <typename T>
std::string ToString(const T* value, size_t size) {
  std::string r = "[";
  for (size_t i = 0; i < size; i++) {
    r = r + std::to_string(value[i]) + ", ";
  }
  r = r + "]";
  return r;
}

/*
 * get debug string of vector
 * param[in] v vector
 * return vector's debug string
 */
template <typename T>
std::string DebugString(const std::vector<T>& v) {
  std::ostringstream oss;
  oss << "[";
  if (v.size() > 0) {
    for (size_t i = 0; i < v.size() - 1; ++i) {
      oss << v[i] << ", ";
    }
    oss << v[v.size() - 1];
  }
  oss << "]";
  return oss.str();
}

template <typename T>
std::string DebugString(const std::vector<std::pair<T, T>>& v) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i != 0) {
      oss << ", ";
    }
    oss << "(" << v[i].first << ", " <<v[i].second << ")";
  }
  oss << "]";
  return oss.str();
}

template <typename T>
std::string Shape2String(const T& shape) {
  std::ostringstream oss;
  oss << "[";
  if (shape.GetDimNum() > 0) {
    for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
      oss << shape.GetDim(i) << ", ";
    }
    oss << shape.GetDim(shape.GetDimNum() - 1);
  }
  oss << "]";
  return oss.str();
}

}  // namespace ops
#endif  // CANN_OPS_BUILT_IN_OP_UTIL_H_
