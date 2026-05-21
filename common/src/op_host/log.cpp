#ifdef BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG

const static std::string g_msg = R"(
{
  "error_info_list": [
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Nullptr",
      "ErrCode": "EZ0035",
      "ErrMessage": "Internal pointer [%s] is null. Context: %s.",
      "Arglist": "object_name, context",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the operator inputs/attributes are correctly registered and the runtime context is properly initialized. If the problem persists, report this issue with reproducer."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Memory_Allocation",
      "ErrCode": "EZ0036",
      "ErrMessage": "Failed to allocate memory for %s in operator %s.",
      "Arglist": "object_name, op_name",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check device memory usage, reduce model size or input shape, and retry."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Tiling",
      "ErrCode": "EZ0037",
      "ErrMessage": "Tiling calculation failed in operator %s. Reason: %s.",
      "Arglist": "op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the input shape and dtype combination is within the supported range, or submit an issue with a reproducer."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Type_Mapping",
      "ErrCode": "EZ0038",
      "ErrMessage": "Type mapping failed in operator %s. Reason: %s.",
      "Arglist": "op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Verify the input dtype/format is in the supported list of this operator."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Memory_Operation",
      "ErrCode": "EZ0039",
      "ErrMessage": "Memory operation [%s] failed in operator %s. Reason: %s.",
      "Arglist": "operation, op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check whether the destination buffer size is sufficient and not nullptr. If the problem persists, report this issue with reproducer."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Registry",
      "ErrCode": "EZ0040",
      "ErrMessage": "Registry error in operator %s. Reason: %s.",
      "Arglist": "op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check that the operator package is properly installed and the platform is supported."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Context",
      "ErrCode": "EZ0041",
      "ErrMessage": "Context error in operator %s. Reason: %s.",
      "Arglist": "op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Check the runtime version compatibility and verify the operator graph is correctly built."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Function_Failed",
      "ErrCode": "EZ0042",
      "ErrMessage": "Function [%s] execution failed in operator %s. Reason: %s.",
      "Arglist": "function_name, op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "See the earlier error log of the inner function for the actual cause."
      }
    },
    {
      "errClass": "Operator Errors",
      "errTitle": "Internal_Error_Platform",
      "ErrCode": "EZ0043",
      "ErrMessage": "Platform error in operator %s. Reason: %s.",
      "Arglist": "op_name, reason",
      "suggestion": {
        "Possible Cause": "N/A",
        "Solution": "Confirm the NPU model and CANN package version match the operator's supported platform list."
      }
    }
  ]
}
)";
REG_FORMAT_ERROR_MSG(g_msg.c_str(), g_msg.length());

#endif
