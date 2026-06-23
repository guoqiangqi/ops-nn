# conftest.py — pytest configuration for GlobalLpPool white-box tests
def pytest_addoption(parser):
    parser.addoption("--cases-file", action="store", default="S5_mapped_cases_high.json")
