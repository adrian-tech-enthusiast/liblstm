/**
 * @file lstm_output.c
 * @brief What the three kinds of output mean: how a number, a yes or no and a class are shown, what may be
 *   expected of them, and what their loss and their accuracy are. The forward and the backward pass ask
 *   here.
 */

#include <math.h>
#include <activation.h>
#include <loss.h>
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
    (void)isoftmax(raw_output->items, output->items, raw_output->capacity); // It gives its output back.
    return;
  }
  for (int i = 0; i < raw_output->capacity; i++) {
    double raw = raw_output->items[i];
    output->items[i] = (kind == LSTM_OUTPUT_YES_NO) ? isigmoid(raw) : raw;
  }
}

/** {@inheritdoc} */
int lstm_internal_output_is_allowed(enum lstm_output kind, const double *expected, int count) {
  double sum = 0.0;
  for (int i = 0; i < count; i++) {
    if (!isfinite(expected[i])) {
      return 0;
    }
    if (kind != LSTM_OUTPUT_NUMBER && (expected[i] < 0.0 || expected[i] > 1.0)) {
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
  *gradient_out = 2.0 * iquadratic_loss_derivative(expected, raw);
  return 2.0 * iquadratic_loss(expected, raw);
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
  *gradient_out = ibinary_cross_entropy_derivative(expected, raw);
  return ibinary_cross_entropy(expected, raw);
}

/** {@inheritdoc} */
double lstm_internal_output_loss(enum lstm_output kind, const struct vector *raw_output, const double *expected, struct vector *error) {
  int count = raw_output->capacity;
  if (kind == LSTM_OUTPUT_CLASS) {
    // It gives its output back, and refuses only targets that aren't probabilities.
    (void)isoftmax_cross_entropy_distribution_derivative(raw_output->items, expected, count, error->items);
    return isoftmax_cross_entropy_distribution(raw_output->items, expected, count);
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

/** {@inheritdoc} */
int lstm_internal_output_find_largest(const double *values, int count) {
  int largest = 0;
  for (int i = 1; i < count; i++) {
    if (values[i] > values[largest]) {
      largest = i;
    }
  }
  return largest;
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
  int count = output->capacity;

  // Classes are one answer together: the likeliest one.
  if (kind == LSTM_OUTPUT_CLASS) {
    int given_class = lstm_internal_output_find_largest(output->items, count);
    int expected_class = lstm_internal_output_find_largest(expected, count);
    return (given_class == expected_class) ? 1.0 : 0.0;
  }

  // The other kinds have one answer for each output.
  int right_count = 0;
  for (int i = 0; i < count; i++) {
    right_count += is_answer_right(kind, output->items[i], expected[i]);
  }
  return (double)right_count / count;
}
