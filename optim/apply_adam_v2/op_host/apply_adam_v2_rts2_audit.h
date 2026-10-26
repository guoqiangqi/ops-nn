// Private source-only RTS2 observation. Not part of the formal operator tree.
#ifndef APPLY_ADAM_V2_RTS2_AUDIT_H
#define APPLY_ADAM_V2_RTS2_AUDIT_H

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <unistd.h>

namespace ApplyAdamV2Rts2Audit {
inline void JsonString(const char* value) noexcept
{
    if (value == nullptr) {
        std::fputs("null", stderr);
        return;
    }
    std::fputc('"', stderr);
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(value); *p != 0; ++p) {
        if (*p == '"' || *p == '\\') {
            std::fputc('\\', stderr);
            std::fputc(*p, stderr);
        } else if (*p < 0x20) {
            std::fprintf(stderr, "\\u%04x", static_cast<unsigned int>(*p));
        } else {
            std::fputc(*p, stderr);
        }
    }
    std::fputc('"', stderr);
}

inline void Emit(const char* event, const char* role, const void* callback, const void* context,
                 const char* node, const char* source, int line, bool hasStatus = false,
                 std::uint64_t status = 0) noexcept
{
    const int savedErrno = errno;
    Dl_info provider{};
    const bool resolved = ::dladdr(callback, &provider) != 0;
    const auto offset = resolved ? reinterpret_cast<std::uintptr_t>(callback) -
        reinterpret_cast<std::uintptr_t>(provider.dli_fbase) : 0;
    ::flockfile(stderr);
    std::fputs("ADAMV2_RTS2 {\"event\":", stderr);
    JsonString(event);
    std::fputs(",\"role\":", stderr);
    JsonString(role);
    std::fprintf(stderr, ",\"pid\":%ld,\"callback\":\"%p\",\"context\":\"%p\",\"node\":",
                 static_cast<long>(::getpid()), const_cast<void*>(callback), const_cast<void*>(context));
    JsonString(node);
    std::fprintf(stderr, ",\"dladdr_resolved\":%s,\"provider\":", resolved ? "true" : "false");
    JsonString(resolved ? provider.dli_fname : nullptr);
    std::fprintf(stderr, ",\"provider_base\":\"%p\",\"provider_offset\":%llu,\"symbol\":",
                 provider.dli_fbase, static_cast<unsigned long long>(offset));
    JsonString(resolved ? provider.dli_sname : nullptr);
    std::fputs(",\"source_file\":", stderr);
    JsonString(source);
    std::fprintf(stderr, ",\"source_line\":%d,\"implementation_api\":\"gert::OpImplRegisterV2\",\"status\":", line);
    if (hasStatus) {
        std::fprintf(stderr, "%llu", static_cast<unsigned long long>(status));
    } else {
        std::fputs("null", stderr);
    }
    std::fputs("}\n", stderr);
    std::fflush(stderr);
    ::funlockfile(stderr);
    errno = savedErrno;
}

inline int RegistrationObserved(const char* role, const void* callback, const char* source, int line) noexcept
{
    // The preceding original IMPL_OP expression has initialized in this TU.
    // This event does not assert that a process-global registry accepted it.
    Emit("registration_declaration_initialized", role, callback, nullptr, nullptr, source, line);
    return 0;
}

class Invocation {
public:
    Invocation(const char* role, const void* callback, const void* context, const char* node,
               const char* source, int line) noexcept
        : role_(role), callback_(callback), context_(context), node_(node), source_(source), line_(line)
    {
        Emit("callback_enter", role_, callback_, context_, node_, source_, line_);
    }

    template <typename Status>
    Status Returned(Status status) const noexcept
    {
        Emit("callback_return", role_, callback_, context_, node_, source_, line_, true,
             static_cast<std::uint64_t>(status));
        return status;
    }

private:
    const char* role_;
    const void* callback_;
    const void* context_;
    const char* node_;
    const char* source_;
    int line_;
};
} // namespace ApplyAdamV2Rts2Audit

#endif
