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
 * @file examples.h
 * @brief The examples of a training: whether they fit, and how long they are.
 */

#ifndef EXAMPLES_H
#define EXAMPLES_H

#include <stdbool.h>
#include <stddef.h>
#include "../include/lstm_example.h"
#include "../include/lstm_model.h"
#include "../include/lstm_status_codes.h"

/**
 * What each example has to be like.
 */
struct lstm_example_form {

  /**
   * How many numbers a step of the input has.
   *
   * @var size_t input_size.
   */
  size_t input_size;

  /**
   * How many numbers a step of the expected output has.
   *
   * @var size_t output_size.
   */
  size_t output_size;

  /**
   * What the output is.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * True when the expected output belongs to the last steps of the input, and so can't be longer.
   *
   * @var bool is_answer_inside.
   */
  bool is_answer_inside;
};

/**
 * How many steps the longest input and the longest expected output of some examples have.
 */
struct lstm_longest {

  /**
   * The steps of the longest input.
   *
   * @var size_t input_steps.
   */
  size_t input_steps;

  /**
   * The steps of the longest expected output.
   *
   * @var size_t expected_steps.
   */
  size_t expected_steps;
};

/**
 * Check every example, before the first one runs.
 *
 * @param const struct lstm_example_form *form
 *   What they have to be like.
 * @param const struct lstm_example *examples
 *   The examples, or NULL.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, or LSTM_NO_PROBABILITY.
 */
enum lstm_status lstm_internal_examples_check(const struct lstm_example_form *form, const struct lstm_example *examples, size_t example_count);

/**
 * Find how much room the examples need.
 *
 * @param const struct lstm_example *examples
 *   The examples, which are checked.
 * @param size_t example_count
 *   How many there are.
 *
 * @return struct lstm_longest
 *   The steps of the longest ones.
 */
struct lstm_longest lstm_internal_examples_find_longest(const struct lstm_example *examples, size_t example_count);

/**
 * Count the rows of all expected outputs.
 *
 * @param const struct lstm_example *examples
 *   The examples, which are checked.
 * @param size_t example_count
 *   How many there are.
 *
 * @return size_t
 *   The number of rows.
 */
size_t lstm_internal_examples_count_rows(const struct lstm_example *examples, size_t example_count);

#endif // EXAMPLES_H
