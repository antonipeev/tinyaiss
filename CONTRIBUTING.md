# Contributing

This is primarily a personal learning project, but bug fixes and improvements are welcome.

## Quick Guidelines

- Follow existing code style (see below)
- Add tests for new functionality
- Keep it simple - this is an educational implementation

## Code Style

**Naming**:
- Types/Classes: `PascalCase`
- Functions: `snake_case`
- Member variables: `snake_case_` (trailing underscore)

**Organization**:
- Header files minimal, implementation in .cpp
- Includes: standard library, then project headers

## Building

```bash
mkdir build && cd build
cmake ..
cmake --build .
ctest --output-on-failure
./example_usage
```

Tests live in `tests/test_tinyaiss.cpp` (no test framework, to stay dependency-free).
Test names start with the requirement they cover, e.g. `BR_005_...`; `ctest -R BR-005` runs one group.
For memory checking, configure with `-DTINYAISS_SANITIZE=ON`.
