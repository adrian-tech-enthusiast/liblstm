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
 * @file output.c
 * @brief What the three kinds of output mean: how a number, a yes or no and a class are shown, what
 *   may be expected of them, and what their loss is.
 */

#include <math.h>
#include <stdbool.h>
#include <activation.h>
#include <loss.h>
#include <num.h>
#include "output.h"

/**
 * How far the expected probabilities of the classes may be from 1 together: 0.7 + 0.2 + 0.1 isn't
 * exactly 1.
 */
#define CLASS_SUM_TOLERANCE 1e-9

/**
 * From which probability on an output is a yes.
 */
#define YES_LIMIT 0.5

/** {@inheritdoc} */
bool lstm_internal_output_is_known(enum lstm_output output) {
  return output == LSTM_OUTPUT_NUMBER || output == LSTM_OUTPUT_YES_NO || output == LSTM_OUTPUT_CLASS;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_output_show(enum lstm_output output, const double *raw, double *shown_out, size_t count) {
  // The softmax looks at all classes at once. It takes -infinity, which is a sum that was too large
  // here.
  if (output == LSTM_OUTPUT_CLASS) {
    bool is_right = (activation_softmax(raw, shown_out, count) == ACTIVATION_OK && num_are_finite(raw, count));
    return is_right ? LSTM_OK : LSTM_RESULT_NOT_FINITE;
  }
  if (!num_are_finite(raw, count)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  for (size_t i = 0; i < count; i++) {
    shown_out[i] = (output == LSTM_OUTPUT_YES_NO) ? activation_sigmoid(raw[i]) : raw[i];
  }
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_output_check(enum lstm_output output, const double *expected, size_t count) {
  if (!num_are_finite(expected, count)) {
    return LSTM_NOT_FINITE;
  }
  if (output == LSTM_OUTPUT_NUMBER) {
    return LSTM_OK;
  }
  if (!num_are_probabilities(expected, count)) {
    return LSTM_NO_PROBABILITY;
  }

  // A step has one class, or a share of each that together make 1.
  double sum = num_sum(expected, count);
  bool is_wrong_sum = (output == LSTM_OUTPUT_CLASS && fabs(sum - 1.0) > CLASS_SUM_TOLERANCE);
  return is_wrong_sum ? LSTM_NO_PROBABILITY : LSTM_OK;
}

/**
 * Compare each yes or no of a step with the expected one.
 *
 * @param const double *raw
 *   The raw output, whose sigmoid is the probability of a yes.
 * @param const double *expected
 *   The expected probabilities.
 * @param double *d_raw_out
 *   Receives the gradient by the raw output.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The mean of their binary cross-entropies.
 */
static double compare_yes_no(const double *raw, const double *expected, double *d_raw_out, size_t count) {
  double loss_sum = 0.0;
  for (size_t i = 0; i < count; i++) {
    double derivative = 0.0;
    loss_sum += loss_binary_cross_entropy_with_derivative(raw[i], expected[i], &derivative);
    d_raw_out[i] = derivative / (double)count;
  }
  return loss_sum / (double)count;
}

/** {@inheritdoc} */
double lstm_internal_output_compare(enum lstm_output output, const double *raw, const double *expected, double *d_raw_out, size_t count) {
  if (output == LSTM_OUTPUT_YES_NO) {
    return compare_yes_no(raw, expected, d_raw_out, count);
  }

  // After a refusal the loss is NaN.
  double loss = (double)NAN;
  enum loss_status status = (output == LSTM_OUTPUT_CLASS) ? loss_softmax_cross_entropy_distribution_with_gradient(raw, expected, d_raw_out, count, &loss) : loss_mean_squared_error_with_gradient(raw, expected, d_raw_out, count, &loss);
  return (status == LOSS_OK) ? loss : (double)NAN;
}

/** {@inheritdoc} */
size_t lstm_internal_output_find_class(const double *values, size_t class_count) {
  double largest = num_largest(values, class_count);
  size_t likeliest = 0;
  while (likeliest + 1 < class_count && values[likeliest] < largest) {
    likeliest++;
  }
  return likeliest;
}

/** {@inheritdoc} */
size_t lstm_internal_output_count_right(enum lstm_output output, const double *shown, const double *expected, size_t count) {
  if (output == LSTM_OUTPUT_CLASS) {
    size_t given_class = lstm_internal_output_find_class(shown, count);
    size_t right_class = lstm_internal_output_find_class(expected, count);
    return (given_class == right_class) ? 1 : 0;
  }
  size_t right_count = 0;
  for (size_t i = 0; i < count && output == LSTM_OUTPUT_YES_NO; i++) {
    bool is_given = (shown[i] >= YES_LIMIT);
    bool is_expected = (expected[i] >= YES_LIMIT);
    right_count += (is_given == is_expected);
  }
  return right_count;
}
