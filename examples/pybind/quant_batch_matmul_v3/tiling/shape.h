#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <sstream>
#include <algorithm>
#include <numeric>

class GeShape {
public:
    using DimType = uint64_t;
    using Container = std::vector<DimType>;

    // 默认构造
    GeShape() = default;
    
    // 初始化列表构造 {1, 3, 224, 224}
    GeShape(std::initializer_list<DimType> dims) : dims_(dims) {}
    
    // vector 构造
    explicit GeShape(const Container& dims) : dims_(dims) {}
    explicit GeShape(Container&& dims) : dims_(std::move(dims)) {}
    
    // 获取维度数量
    size_t GetDimNum() const { return dims_.size(); }
    size_t size() const { return dims_.size(); }
    
    // 获取/设置指定维度
    DimType GetDim(size_t index) const { return dims_.at(index); }
    void SetDim(size_t index, DimType value) { dims_.at(index) = value; }
    
    //  operator[] 访问
    DimType operator[](size_t index) const { return dims_[index]; }
    DimType& operator[](size_t index) { return dims_[index]; }
    
    // 获取底层 vector
    const Container& GetDims() const { return dims_; }
    Container& GetDims() { return dims_; }
    
    // 添加维度
    void AppendDim(DimType dim) { dims_.push_back(dim); }
    void InsertDim(size_t index, DimType dim) { 
        dims_.insert(dims_.begin() + index, dim); 
    }
    
    // 删除维度
    void RemoveDim(size_t index) { dims_.erase(dims_.begin() + index); }
    
    // 计算元素总数
    DimType GetElementCount() const {
        if (dims_.empty()) return 0;
        return std::accumulate(dims_.begin(), dims_.end(), 
                               static_cast<DimType>(1), 
                               std::multiplies<DimType>());
    }
    
    // 判断是否为空
    bool IsEmpty() const { return dims_.empty(); }
    bool IsScalar() const { return dims_.empty() || 
                           (dims_.size() == 1 && dims_[0] == 1); }
    
    // 比较
    bool operator==(const GeShape& other) const { return dims_ == other.dims_; }
    bool operator!=(const GeShape& other) const { return dims_ != other.dims_; }
    
    // 拼接两个 shape
    GeShape Concat(const GeShape& other) const {
        GeShape result(dims_);
        result.dims_.insert(result.dims_.end(), 
                          other.dims_.begin(), other.dims_.end());
        return result;
    }
    
    // 切片 [start, end)
    GeShape Slice(size_t start, size_t end) const {
        if (start > end || end > dims_.size()) return GeShape();
        return GeShape(Container(dims_.begin() + start, dims_.begin() + end));
    }
    
    // 转字符串
    std::string ToString() const {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < dims_.size(); ++i) {
            if (i > 0) oss << ",";
            oss << dims_[i];
        }
        oss << "]";
        return oss.str();
    }

private:
    Container dims_;
};
