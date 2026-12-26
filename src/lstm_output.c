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
int lstm_output_is_known(enum lstm_output kind) {
  if (kind == LSTM_OUTPUT_NUMBER || kind == LSTM_OUTPUT_YES_NO || kind == LSTM_OUTPUT_CLASS) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
void lstm_output_show(enum lstm_output kind, const struct vector *raw_output, struct vector *output) {
  // The softmax looks at all classes at once.
  if (kind == LSTM_OUTPUT_CLASS) {
    (void)isoftmax(raw_output->items, output->items, raw_output->capacity);
    return;
  }
  for (int i = 0; i < raw_output->capacity; i++) {
    double raw = raw_output->items[i];
    output->items[i] = (kind == LSTM_OUTPUT_YES_NO) ? isigmoid(raw) : raw;
  }
}

/** {@inheritdoc} */
int lstm_output_accepts(enum lstm_output kind, const double *expected, int count) {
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

/** {@inheritdoc} */
double lstm_output_loss(enum lstm_output kind, const struct vector *raw_output, const double *expected, struct vector *error) {
  int count = raw_output->capacity;
  if (kind == LSTM_OUTPUT_CLASS) {
    (void)isoftmax_cross_entropy_distribution_derivative(raw_output->items, expected, count, error->items);
    return isoftmax_cross_entropy_distribution(raw_output->items, expected, count);
  }

  // The mean over the outputs. The squared error is twice the quadratic loss.
  double loss = 0.0;
  for (int i = 0; i < count; i++) {
    double raw = raw_output->items[i];
    if (kind == LSTM_OUTPUT_YES_NO) {
      loss += ibinary_cross_entropy(expected[i], raw);
      error->items[i] = ibinary_cross_entropy_derivative(expected[i], raw) / count;
    } else {
      loss += 2.0 * iquadratic_loss(expected[i], raw);
      error->items[i] = 2.0 * iquadratic_loss_derivative(expected[i], raw) / count;
    }
  }
  return loss / count;
}

/**
 * Find the largest of some numbers.
 *
 * @param const double *values
 *   The numbers.
 * @param int count
 *   How many there are, at least 1.
 *
 * @return int
 *   The index of the largest one; the first of them when several are equal.
 */
static int find_largest(const double *values, int count) {
  int largest = 0;
  for (int i = 1; i < count; i++) {
    if (values[i] > values[largest]) {
      largest = i;
    }
  }
  return largest;
}

/** {@inheritdoc} */
double lstm_output_accuracy(enum lstm_output kind, const struct vector *output, const double *expected) {
  int count = output->capacity;

  // Classes are one answer together: the likeliest one.
  if (kind == LSTM_OUTPUT_CLASS) {
    int given_class = find_largest(output->items, count);
    int expected_class = find_largest(expected, count);
    return (given_class == expected_class) ? 1.0 : 0.0;
  }

  // The other kinds have one answer for each output.
  int right_count = 0;
  for (int i = 0; i < count; i++) {
    int is_right = fabs(output->items[i] - expected[i]) < NUMBER_TOLERANCE;
    if (kind == LSTM_OUTPUT_YES_NO) {
      is_right = (output->items[i] >= YES_LIMIT) == (expected[i] >= YES_LIMIT);
    }
    right_count += is_right;
  }
  return (double)right_count / count;
}
