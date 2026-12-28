/**
 * @file allocation_unit_tests.h
 * @brief The tests of missing memory: each request of a training fails once, and a training after the longest
 *   sequence asks for none.
 */

#ifndef ALLOCATION_UNIT_TESTS_H
#define ALLOCATION_UNIT_TESTS_H

/**
 * Run the tests of missing memory.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed; otherwise EXIT_FAILURE.
 */
int run_allocation_unit_tests(void);

#endif // ALLOCATION_UNIT_TESTS_H
