/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file classes_unit_tests.c
 * @brief The tests of classes as a matrix, and back.
 */

#include <math.h>
#include <stdbool.h>
#include <test.h>
#include "../include/lstm_classes.h"
#include "classes_unit_tests.h"
#include "samples.h"

/**
 * Check a row for each class, and the way back.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_both_ways(void) {
  static const size_t classes[] = {2, 0, 3, 3, 1};
  static const double expected[] = {
    0.0, 0.0, 1.0, 0.0,
    1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 1.0,
    0.0, 1.0, 0.0, 0.0,
  };
  struct matrix *matrix = NULL;
  enum lstm_status status = lstm_classes_to_matrix(4, classes, 5, &matrix);
  size_t failures = sample_check_status("five classes as a matrix: the status", status, LSTM_OK);
  failures += unit_test_report("five classes as a matrix", "it is there", matrix != NULL);
  if (matrix == NULL) {
    return failures;
  }
  failures += unit_test_report("five classes as a matrix", "it has a row for each step", matrix->row_count == 5 && matrix->column_count == 4);
  failures += unit_test_array("five classes as a matrix", matrix->items, expected, 20);
  size_t again[6] = {9, 9, 9, 9, 9, 9};
  status = lstm_matrix_to_classes(matrix, again, 5);
  failures += sample_check_status("the matrix as classes: the status", status, LSTM_OK);
  for (size_t i = 0; i < 5; i++) {
    unit_test_begin_numbered_case("the matrix as classes, step", i);
    failures += unit_test_size("its class", again[i], classes[i]);
    unit_test_end_case();
  }
  failures += unit_test_size("the matrix as classes: the number behind them", again[5], 9);
  matrix_destroy(&matrix);
  return failures;
}

/**
 * Check the smallest number of classes, which is one: each step has it.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_one_class(void) {
  static const size_t classes[] = {0, 0};
  static const double expected[] = {1.0, 1.0};
  struct matrix *matrix = NULL;
  enum lstm_status status = lstm_classes_to_matrix(1, classes, 2, &matrix);
  size_t failures = sample_check_status("two steps with the only class: the status", status, LSTM_OK);
  bool has_shape = (matrix != NULL && matrix->row_count == 2 && matrix->column_count == 1);
  failures += unit_test_report("two steps with the only class", "the matrix has two rows and one column", has_shape);
  if (has_shape) {
    failures += unit_test_array("two steps with the only class", matrix->items, expected, 2);
  }
  matrix_destroy(&matrix);
  return failures;
}

/**
 * Check the likeliest class of rows that have more than one number above 0.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_likeliest(void) {
  static const char *const names[] = {"the largest in the middle", "the first of two equal ones", "the smallest step above another one", "negative numbers", "a zero with a sign"};
  double numbers[] = {
    0.25, 0.5, 0.25,
    0.125, 0.4375, 0.4375,
    0.4, 0.3, 0.40000000000000008,
    -3.0, -1.0, -2.0,
    -0.0, 0.0, -1.0,
  };
  static const size_t expected[] = {1, 1, 2, 1, 0};
  const struct matrix matrix = {.items = numbers, .row_count = 5, .column_count = 3};
  size_t classes[5] = {9, 9, 9, 9, 9};
  enum lstm_status status = lstm_matrix_to_classes(&matrix, classes, 5);
  size_t failures = sample_check_status("the likeliest classes: the status", status, LSTM_OK);
  for (size_t i = 0; i < 5; i++) {
    unit_test_begin_case(names[i]);
    failures += unit_test_size("the likeliest class", classes[i], expected[i]);
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check what the way to a matrix refuses.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_classes(void) {
  static const size_t classes[] = {1, 0, 2};
  static const size_t high_first_classes[] = {3, 0, 2};
  static const char *const names[] = {"no class at all", "a last class that is as large as their number", "a first class that is as large as their number", "no array", "no step"};
  static const size_t class_counts[] = {0, 2, 3, 3, 3};
  static const size_t *const arrays[] = {classes, classes, high_first_classes, NULL, classes};
  static const size_t step_counts[] = {3, 3, 3, 3, 0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    double number = 0.0;
    struct matrix other = {.items = &number, .row_count = 1, .column_count = 1};
    struct matrix *matrix = &other;
    enum lstm_status status = lstm_classes_to_matrix(class_counts[i], arrays[i], step_counts[i], &matrix);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_BAD_ARGUMENT);
    failures += unit_test_null("the matrix", matrix);
    unit_test_end_case();
  }
  enum lstm_status status = lstm_classes_to_matrix(3, classes, 3, NULL);
  return failures + sample_check_status("classes without a place for the matrix: the status", status, LSTM_BAD_ARGUMENT);
}

/**
 * Check what the way back refuses.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_matrices(void) {
  double numbers[] = {0.0, 1.0, 1.0, 0.0};
  double with_nan[] = {0.0, 1.0, 1.0, (double)NAN};
  double with_infinity[] = {0.0, 1.0, (double)INFINITY, 0.0};
  const struct matrix right = {.items = numbers, .row_count = 2, .column_count = 2};
  const struct matrix no_array = {.items = NULL, .row_count = 2, .column_count = 2};
  const struct matrix nan_matrix = {.items = with_nan, .row_count = 2, .column_count = 2};
  const struct matrix infinite_matrix = {.items = with_infinity, .row_count = 2, .column_count = 2};
  static const char *const names[] = {"no matrix", "a matrix without its array", "room for one step too few", "room for one step too many", "a last number that isn't one", "an infinite number"};
  const struct matrix *const matrices[] = {NULL, &no_array, &right, &right, &nan_matrix, &infinite_matrix};
  static const size_t step_counts[] = {2, 2, 1, 3, 2, 2};
  static const enum lstm_status statuses[] = {LSTM_BAD_ARGUMENT, LSTM_BAD_ARGUMENT, LSTM_BAD_ARGUMENT, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, LSTM_NOT_FINITE};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    size_t classes[3] = {9, 9, 9};
    enum lstm_status status = lstm_matrix_to_classes(matrices[i], classes, step_counts[i]);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, statuses[i]);
    failures += unit_test_report("the classes", "they are as they were", classes[0] == 9 && classes[1] == 9 && classes[2] == 9);
    unit_test_end_case();
  }
  enum lstm_status status = lstm_matrix_to_classes(&right, NULL, 2);
  return failures + sample_check_status("a matrix without a place for its classes: the status", status, LSTM_BAD_ARGUMENT);
}

/** {@inheritdoc} */
size_t run_classes_unit_tests(void) {
  size_t failures = check_both_ways();
  failures += check_one_class();
  failures += check_likeliest();
  failures += check_refused_classes();
  failures += check_refused_matrices();
  return failures;
}
