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
 * @file lstm_output.h
 * @brief What the three kinds of output mean. Only this part asks which kind it is.
 */

#ifndef LSTM_OUTPUT_H
#define LSTM_OUTPUT_H

#include "../include/lstm.h"

/**
 * Tell whether a kind of output is one of the enum's values.
 *
 * @param enum lstm_output kind
 *   The kind.
 *
 * @return int
 *   1 when it is; otherwise 0.
 */
int lstm_internal_output_is_known(enum lstm_output kind);

/**
 * Turn the raw output of a step into its output: the same numbers, their sigmoid or their softmax.
 *
 * @param enum lstm_output kind
 *   The kind of output, a known one.
 * @param const struct vector *raw_output
 *   The raw output, all of it finite.
 * @param struct vector *output
 *   Where the output is written, as many numbers.
 */
void lstm_internal_output_show(enum lstm_output kind, const struct vector *raw_output, struct vector *output);

/**
 * Tell whether numbers can be the expected output of a step: finite ones, for a yes or no from 0 to
 * 1, and for classes probabilities that add up to 1.
 *
 * @param enum lstm_output kind
 *   The kind of output, a known one.
 * @param const double *expected
 *   The numbers.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   1 when they can; otherwise 0.
 */
int lstm_internal_output_is_allowed(enum lstm_output kind, const double *expected, int count);

/**
 * Compute the loss of one step, and its gradient by the raw output.
 *
 * It is the mean squared error, the mean binary cross-entropy, or the cross-entropy, which is a sum
 * over the classes. The last two come from the raw output, so a very sure answer doesn't overflow.
 *
 * @param enum lstm_output kind
 *   The kind of output, a known one.
 * @param const struct vector *raw_output
 *   The raw output.
 * @param const double *expected
 *   The expected output, as many numbers, which lstm_internal_output_is_allowed() allows.
 * @param struct vector *error
 *   Where the gradient is written, as many numbers.
 *
 * @return double
 *   The loss. NaN when the classes have no gradient, because the expected output is the error
 *   itself.
 */
double lstm_internal_output_loss(enum lstm_output kind, const struct vector *raw_output, const double *expected, struct vector *error);

/**
 * Give the share of right answers of one step, as struct lstm_cell_training_result describes it.
 *
 * @param enum lstm_output kind
 *   The kind of output, a known one.
 * @param const struct vector *output
 *   The output.
 * @param const double *expected
 *   The expected output, as many numbers.
 *
 * @return double
 *   The share, from 0 to 1. For classes, it is 0 or 1.
 */
double lstm_internal_output_accuracy(enum lstm_output kind, const struct vector *output, const double *expected);

#endif // LSTM_OUTPUT_H
