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
 * @file lstm_output.c
 * @brief What the three kinds of output mean: how a number, a yes or no and a class are shown, what
 *   may be expected of them, and what their loss and their accuracy are. The forward and the
 *   backward pass ask here.
 */

#include <math.h>
#include <activation.h>
#include <loss.h>
#include <num.h>
#include "lstm_output.h"

/**
 * How far a number may be from the expected one and still count as right.
 */
#define NUMBER_TOLERANCE 0.001

/**
 * Where a probability becomes a yes.
 */
#define YES_LIMIT 0.5

/**
 * How far the expected probabilities of the classes may be from 1 together: 0.7 + 0.2 + 0.1 isn't
 * exactly 1.
 */
#define CLASS_SUM_TOLERANCE 1e-9

/** {@inheritdoc} */
int lstm_internal_output_is_known(enum lstm_output kind) {
  if (kind == LSTM_OUTPUT_NUMBER || kind == LSTM_OUTPUT_YES_NO || kind == LSTM_OUTPUT_CLASS) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
void lstm_internal_output_show(enum lstm_output kind, const struct vector *raw_output, struct vector *output) {
  // The softmax looks at all classes at once.
  if (kind == LSTM_OUTPUT_CLASS) {
    (void)activation_softmax(raw_output->items, output->items, raw_output->count); // It refuses only numbers that aren't finite.
    return;
  }
  for (int i = 0; i < raw_output->count; i++) {
    double raw = raw_output->items[i];
    output->items[i] = (kind == LSTM_OUTPUT_YES_NO) ? activation_sigmoid(raw) : raw;
  }
}

/** {@inheritdoc} */
int lstm_internal_output_is_allowed(enum lstm_output kind, const double *expected, int count) {
  double sum = 0.0;
  for (int i = 0; i < count; i++) {
    if (!isfinite(expected[i])) {
      return 0;
    }
    if (kind != LSTM_OUTPUT_NUMBER && !num_is_probability(expected[i])) {
      return 0;
    }
    sum += expected[i];
  }

  // One step has one class, or a share of each that together make 1.
  if (kind == LSTM_OUTPUT_CLASS && fabs(sum - 1.0) > CLASS_SUM_TOLERANCE) {
    return 0;
  }
  return 1;
}

/**
 * Compare a number with the expected one. The squared error is twice the quadratic loss.
 *
 * @param double raw
 *   The raw output, which is the number itself.
 * @param double expected
 *   The expected number.
 * @param double *gradient_out
 *   Where the gradient by the raw output is written.
 *
 * @return double
 *   The squared error.
 */
static double compare_number(double raw, double expected, double *gradient_out) {
  *gradient_out = 2.0 * loss_quadratic_derivative(raw, expected);
  return 2.0 * loss_quadratic(raw, expected);
}

/**
 * Compare the probability of a yes with the expected one.
 *
 * @param double raw
 *   The raw output, whose sigmoid is the probability.
 * @param double expected
 *   The expected probability.
 * @param double *gradient_out
 *   Where the gradient by the raw output is written.
 *
 * @return double
 *   The binary cross-entropy.
 */
static double compare_yes_no(double raw, double expected, double *gradient_out) {
  *gradient_out = loss_binary_cross_entropy_derivative(raw, expected);
  return loss_binary_cross_entropy(raw, expected);
}

/**
 * Find the right class when only one class is expected.
 *
 * @param const double *expected
 *   The expected probabilities of the classes.
 * @param int count
 *   How many there are.
 *
 * @return int
 *   The index of the class with the probability 1. It is -1 when several classes have a share.
 */
static int find_only_class(const double *expected, int count) {
  int likeliest = (int)num_find_largest(expected, (size_t)count);
  if (expected[likeliest] != 1.0) {
    return -1;
  }
  for (int i = 0; i < count; i++) {
    if (i != likeliest && expected[i] != 0.0) {
      return -1;
    }
  }
  return likeliest;
}

/**
 * Compare the classes of a step with the expected ones.
 *
 * @param const struct vector *raw_output
 *   The raw outputs, whose softmax are the probabilities.
 * @param const double *expected
 *   The expected probabilities.
 * @param struct vector *error
 *   Where the gradient by the raw outputs is written.
 *
 * @return double
 *   The cross-entropy. NaN when the expected output is the error itself, and there is no gradient.
 */
static double compare_classes(const struct vector *raw_output, const double *expected, struct vector *error) {
  const double *raw = raw_output->items;
  int count = raw_output->count;

  // A single right class has a function of its own, whose gradient keeps the digits of a sure
  // answer.
  int right_class = find_only_class(expected, count);
  if (right_class >= 0) {
    (void)loss_softmax_cross_entropy_derivative(raw, count, right_class, error->items); // It refuses only numbers that aren't finite.
    return loss_softmax_cross_entropy(raw, count, right_class);
  }
  const double *gradient = loss_softmax_cross_entropy_distribution_derivative(raw, expected, count, error->items);
  return (gradient == NULL) ? (double)NAN : loss_softmax_cross_entropy_distribution(raw, expected, count);
}

/** {@inheritdoc} */
double lstm_internal_output_loss(enum lstm_output kind, const struct vector *raw_output, const double *expected, struct vector *error) {
  int count = raw_output->count;
  if (kind == LSTM_OUTPUT_CLASS) {
    return compare_classes(raw_output, expected, error);
  }

  // The mean over the outputs.
  double loss_sum = 0.0;
  for (int i = 0; i < count; i++) {
    double raw = raw_output->items[i];
    double gradient = 0.0;
    loss_sum += (kind == LSTM_OUTPUT_YES_NO) ? compare_yes_no(raw, expected[i], &gradient) : compare_number(raw, expected[i], &gradient);
    error->items[i] = gradient / count;
  }
  return loss_sum / count;
}

/**
 * Tell whether one number or one yes or no is right.
 *
 * @param enum lstm_output kind
 *   The kind of output, not a class.
 * @param double given
 *   The output.
 * @param double expected
 *   The expected output.
 *
 * @return int
 *   1 when a number is close enough, or a probability on the right side; otherwise 0.
 */
static int is_answer_right(enum lstm_output kind, double given, double expected) {
  if (kind == LSTM_OUTPUT_YES_NO) {
    return (given >= YES_LIMIT) == (expected >= YES_LIMIT);
  }
  return fabs(given - expected) < NUMBER_TOLERANCE;
}

/** {@inheritdoc} */
double lstm_internal_output_accuracy(enum lstm_output kind, const struct vector *output, const double *expected) {
  int count = output->count;

  // Classes are one answer together: the likeliest one.
  if (kind == LSTM_OUTPUT_CLASS) {
    size_t given_class = num_find_largest(output->items, (size_t)count);
    size_t expected_class = num_find_largest(expected, (size_t)count);
    return (given_class == expected_class) ? 1.0 : 0.0;
  }

  // The other kinds have one answer for each output.
  int right_count = 0;
  for (int i = 0; i < count; i++) {
    right_count += is_answer_right(kind, output->items[i], expected[i]);
  }
  return (double)right_count / count;
}
