# Operator development workflow

For Ascend operator changes in this repository:

- After a functional revision is implemented, build, install, and run the relevant validation before committing it.
- Once the intended validation passes, create a Git commit for that verified revision; do not leave a verified functional revision uncommitted.
- Keep build, install, test, and diagnostic logs under an operator-specific directory such as `/home/z00943848/test/special_test_results/<operator_name>/<phase>/`; do not write logs directly into `/home/z00943848/test`.
- Preserve the original warnings and errors in the phase log and record the command exit code and validation scope.
