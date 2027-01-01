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
 * @file output.h
 * @brief What the three kinds of output mean: how a number, a yes or no and a class are shown, what
 *   may be expected of them, and what their loss is.
 */

#ifndef OUTPUT_H
#define OUTPUT_H

#include <stdbool.h>
#include <stddef.h>
#include "../include/lstm_model.h"
#include "../include/lstm_status_codes.h"

/**
 * Tell whether a number is a kind of output.
 *
 * @param enum lstm_output output
 *   The kind, which can come from a program or from a file.
 *
 * @return bool
 *   True when it is one of enum lstm_output.
 */
bool lstm_internal_output_is_known(enum lstm_output output);

/**
 * Turn the raw output of a step into the one that a program sees: the same number, its sigmoid, or
 * the softmax of all.
 *
 * @param enum lstm_output output
 *   The kind.
 * @param const double *raw
 *   The raw output.
 * @param double *shown_out
 *   Receives the output.
 * @param size_t count
 *   How many numbers the output of a step has.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE for a raw output that isn't finite.
 */
enum lstm_status lstm_internal_output_show(enum lstm_output output, const double *raw, double *shown_out, size_t count);

/**
 * Check the expected output of a step.
 *
 * @param enum lstm_output output
 *   The kind.
 * @param const double *expected
 *   The expected output.
 * @param size_t count
 *   How many numbers the output of a step has.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_NOT_FINITE, or LSTM_NO_PROBABILITY.
 */
enum lstm_status lstm_internal_output_check(enum lstm_output output, const double *expected, size_t count);

/**
 * Compare the raw output of a step with the expected one.
 *
 * @param enum lstm_output output
 *   The kind.
 * @param const double *raw
 *   The raw output, which is finite.
 * @param const double *expected
 *   The expected output, which is checked.
 * @param double *d_raw_out
 *   Receives the gradient of the loss by the raw output.
 * @param size_t count
 *   How many numbers the output of a step has.
 *
 * @return double
 *   The loss. It isn't finite when a step of the calculation was too large.
 */
double lstm_internal_output_compare(enum lstm_output output, const double *raw, const double *expected, double *d_raw_out, size_t count);

/**
 * Find the likeliest class of a step. Of equal numbers the first one counts.
 *
 * num_has_largest() also tells whether there is one. Here there always is.
 *
 * @param const double *values
 *   A number for each class, all of them finite.
 * @param size_t class_count
 *   How many classes there are, at least 1.
 *
 * @return size_t
 *   The class, counted from 0.
 */
size_t lstm_internal_output_find_class(const double *values, size_t class_count);

/**
 * Count the right answers of a step.
 *
 * @param enum lstm_output output
 *   The kind.
 * @param const double *shown
 *   The output of lstm_internal_output_show().
 * @param const double *expected
 *   The expected output, which is checked.
 * @param size_t count
 *   How many numbers the output of a step has.
 *
 * @return size_t
 *   How many of them are right: at most one of the classes, and each yes or no can be. Numbers
 *   are neither right nor wrong, and give 0.
 */
size_t lstm_internal_output_count_right(enum lstm_output output, const double *shown, const double *expected, size_t count);

#endif // OUTPUT_H
