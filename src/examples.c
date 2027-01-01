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
 * @file examples.c
 * @brief The examples of a training: whether they fit, and how long they are.
 */

#include <num.h>
#include "check.h"
#include "examples.h"
#include "output.h"

/**
 * Check one example.
 *
 * @param const struct lstm_example_form *form
 *   What it has to be like.
 * @param const struct lstm_example *example
 *   The example.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, or LSTM_NO_PROBABILITY.
 */
static enum lstm_status check_example(const struct lstm_example_form *form, const struct lstm_example *example) {
  const struct matrix *expected = example->expected;
  enum lstm_status status = lstm_internal_check_input(example->input, form->input_size);
  if (status != LSTM_OK) {
    return status;
  }
  if (!matrix_has_values(expected) || expected->column_count != form->output_size) {
    return LSTM_BAD_ARGUMENT;
  }
  if (form->is_answer_inside && expected->row_count > example->input->row_count) {
    return LSTM_BAD_ARGUMENT;
  }
  for (size_t row = 0; row < expected->row_count && status == LSTM_OK; row++) {
    const double *expected_row = matrix_view_row(expected, row);
    status = lstm_internal_output_check(form->output, expected_row, form->output_size);
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_examples_check(const struct lstm_example_form *form, const struct lstm_example *examples, size_t example_count) {
  if (examples == NULL || example_count == 0) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = LSTM_OK;
  for (size_t i = 0; i < example_count && status == LSTM_OK; i++) {
    status = check_example(form, &examples[i]);
  }
  return status;
}

/** {@inheritdoc} */
struct lstm_longest lstm_internal_examples_find_longest(const struct lstm_example *examples, size_t example_count) {
  struct lstm_longest longest = {.input_steps = 0, .expected_steps = 0};
  for (size_t i = 0; i < example_count; i++) {
    longest.input_steps = num_larger_size(longest.input_steps, examples[i].input->row_count);
    longest.expected_steps = num_larger_size(longest.expected_steps, examples[i].expected->row_count);
  }
  return longest;
}

/** {@inheritdoc} */
size_t lstm_internal_examples_count_rows(const struct lstm_example *examples, size_t example_count) {
  size_t row_count = 0;
  for (size_t i = 0; i < example_count; i++) {
    row_count += examples[i].expected->row_count;
  }
  return row_count;
}
