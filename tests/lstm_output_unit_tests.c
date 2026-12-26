#include <math.h>
#include <stdlib.h>
#include <test.h>
#include "../include/lstm.h"
#include "lstm_output_unit_tests.h"
#include "test_sequence.h"

/**
 * How far a result may be from the one worked out by hand, relative to a value near 1.
 */
#define TOLERANCE 1e-12

/**
 * The most outputs of a case.
 */
#define MOST_OUTPUTS 3

/**
 * A step whose raw output is known, with its loss worked out by hand.
 */
struct loss_case {

  /**
   * What the case shows.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The kind of output.
   *
   * @var enum lstm_output kind.
   */
  enum lstm_output kind;

  /**
   * How many outputs there are.
   *
   * @var int count.
   */
  int count;

  /**
   * The raw outputs.
   *
   * @var double raw[MOST_OUTPUTS].
   */
  double raw[MOST_OUTPUTS];

  /**
   * The expected outputs.
   *
   * @var double expected[MOST_OUTPUTS].
   */
  double expected[MOST_OUTPUTS];

  /**
   * What the cell shows.
   *
   * @var double output[MOST_OUTPUTS].
   */
  double output[MOST_OUTPUTS];

  /**
   * The loss.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The share of right answers.
   *
   * @var double accuracy.
   */
  double accuracy;
};

/**
 * The cases. The sigmoid of log(3) is 3/4, and the softmax of 0, log(2) and log(5) is 1/8, 2/8 and 5/8.
 */
static const struct loss_case loss_cases[] = {
  {"numbers: (0.5^2 + 1^2) / 2", LSTM_OUTPUT_NUMBER, 2, {1.5, -1.0}, {1.0, 0.0}, {1.5, -1.0}, 0.625, 0.0},
  {"numbers: one of two is right, less than 0.001 away", LSTM_OUTPUT_NUMBER, 2, {1.0, 1.0009765625}, {2.0, 1.0}, {1.0, 1.0009765625}, 0.500000476837158203125, 0.5},
  {"numbers: exactly 0.001 away is wrong", LSTM_OUTPUT_NUMBER, 1, {0.001}, {0.0}, {0.001}, 0.000001, 0.0},
  {"numbers: more than 0.001 away is wrong", LSTM_OUTPUT_NUMBER, 1, {1.001953125}, {1.0}, {1.001953125}, 0.000003814697265625, 0.0},
  {"yes or no: -(log(3/4) + log(3/4)) / 2", LSTM_OUTPUT_YES_NO, 2, {1.0986122886681098, 1.0986122886681098}, {1.0, 1.0}, {0.75, 0.75}, 0.28768207245178092744, 1.0},
  {"yes or no: -(log(3/4) + log(1/4)) / 2, and one is wrong", LSTM_OUTPUT_YES_NO, 2, {1.0986122886681098, 1.0986122886681098}, {1.0, 0.0}, {0.75, 0.75}, 0.83698821678583577, 0.5},
  {"yes or no: -log(sigmoid(0.2)), a yes that isn't sure", LSTM_OUTPUT_YES_NO, 1, {0.2}, {1.0}, {0.549833997312478}, 0.5981388693815918347, 1.0},
  {"yes or no: log(2), and 0.5 counts as a yes", LSTM_OUTPUT_YES_NO, 1, {0.0}, {1.0}, {0.5}, 0.69314718055994530942, 1.0},
  {"yes or no: an expected 0.5 counts as a yes too", LSTM_OUTPUT_YES_NO, 1, {1.0986122886681098}, {0.5}, {0.75}, 0.83698821678583577, 1.0},
  {"yes or no: a very sure and right yes", LSTM_OUTPUT_YES_NO, 1, {1000.0}, {1.0}, {1.0}, 0.0, 1.0},
  {"yes or no: a very sure and wrong yes", LSTM_OUTPUT_YES_NO, 1, {1000.0}, {0.0}, {1.0}, 1000.0, 0.0},
  {"yes or no: a very sure and right no", LSTM_OUTPUT_YES_NO, 1, {-1000.0}, {0.0}, {0.0}, 0.0, 1.0},
  {"yes or no: a very sure and wrong no", LSTM_OUTPUT_YES_NO, 1, {-1000.0}, {1.0}, {0.0}, 1000.0, 0.0},
  {"classes: -log(5/8)", LSTM_OUTPUT_CLASS, 3, {0.0, 0.69314718055994530942, 1.6094379124341003746}, {0.0, 0.0, 1.0}, {0.125, 0.25, 0.625}, 0.47000362924573555365, 1.0},
  {"classes: -log(1/8), and the likeliest class is wrong", LSTM_OUTPUT_CLASS, 3, {0.0, 0.69314718055994530942, 1.6094379124341003746}, {1.0, 0.0, 0.0}, {0.125, 0.25, 0.625}, 2.0794415416798359283, 0.0},
  {"classes: the first of two that are equally likely is the answer", LSTM_OUTPUT_CLASS, 3, {1.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.4223187982515182, 0.4223187982515182, 0.15536240349696362}, 0.8619948040582511, 1.0},
  {"classes: the second of them isn't", LSTM_OUTPUT_CLASS, 3, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, {0.4223187982515182, 0.4223187982515182, 0.15536240349696362}, 0.8619948040582511, 0.0},
  {"classes: 0.7 + 0.2 + 0.1 is 1, but for the rounding", LSTM_OUTPUT_CLASS, 3, {0.0, 0.0, 0.0}, {0.7, 0.2, 0.1}, {0.3333333333333333, 0.3333333333333333, 0.3333333333333333}, 1.0986122886681098, 1.0},
  {"classes: a very sure and wrong one", LSTM_OUTPUT_CLASS, 3, {1000.0, 0.0, -1000.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 2000.0, 0.0},
};

/**
 * Create a cell whose raw output is known: its output weights are 0, so the raw output is the bias.
 *
 * @param enum lstm_output kind
 *   The kind of output.
 * @param int count
 *   How many outputs it has.
 * @param const double *raw
 *   The raw outputs.
 *
 * @return struct lstm_cell*
 *   The cell; otherwise NULL.
 */
static struct lstm_cell *create_known_cell(enum lstm_output kind, int count, const double *raw) {
  struct prng *prng = prng_create(3);
  struct lstm_cell *cell = lstm_cell_create(1, 1, count, 2, 0.0, test_uniform, prng);
  prng_destroy(prng);
  if (cell == NULL) {
    return NULL;
  }
  cell->output_kind = kind;
  int status = matrix_fill(cell->params->w_y, 0.0);
  if (status != 0) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  for (int i = 0; i < count; i++) {
    cell->params->b_y->items[i] = raw[i];
  }
  return cell;
}

/**
 * Check one case.
 *
 * @param const struct loss_case *known
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_loss(const struct loss_case *known) {
  const double input[] = {0.5};
  struct lstm_cell *cell = create_known_cell(known->kind, known->count, known->raw);
  if (cell == NULL) {
    return unit_test_report("the cell can be created", 0, known->name);
  }
  struct test_sequence *sequence = test_sequence_from_tables(cell, 1, 0, input, known->expected);
  struct lstm_cell_training_result *result = (sequence == NULL) ? NULL : lstm_cell_train(cell, sequence->inputs, sequence->outputs, 1);
  int failures = 0;
  if (result == NULL) {
    failures += unit_test_report("the cell can be trained", 0, known->name);
  } else {
    // A loss of 1000 has an absolute error of 1e-13, and one of 0 has none.
    failures += unit_test_array(known->name, cell->timestamps[0]->output->items, known->output, (size_t)known->count, TOLERANCE);
    failures += unit_test_value(known->name, result->loss, known->loss, TOLERANCE);
    failures += unit_test_value(known->name, result->accuracy, known->accuracy, 0.0);
  }

  // The perplexity belongs to classes only.
  if (result != NULL && known->kind == LSTM_OUTPUT_CLASS) {
    double expected_perplexity = exp(known->loss);
    int is_right = result->perplexity == expected_perplexity || fabs((result->perplexity / expected_perplexity) - 1.0) < TOLERANCE;
    failures += unit_test_report("the perplexity is exp(loss)", is_right, known->name);
  } else if (result != NULL) {
    int is_missing = isnan(result->perplexity);
    failures += unit_test_report("the perplexity has no meaning here, and is NAN", is_missing, known->name);
  } else {
    // There is no result, and that is reported.
  }
  lstm_cell_training_result_destroy(result);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that the probabilities of the classes add up to 1, with random weights.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_class_sum(void) {
  struct prng *prng = prng_create(11);
  struct lstm_cell *cell = lstm_cell_create(20, 3, 12, 8, 0.0, test_uniform, prng);
  if (cell == NULL) {
    prng_destroy(prng);
    return unit_test_report("the probabilities add up to 1", 0, "the cell can be created");
  }
  cell->output_kind = LSTM_OUTPUT_CLASS;
  struct test_sequence *sequence = test_sequence_create(cell, 20, 0, prng);
  int status = (sequence == NULL) ? 1 : lstm_cell_forward(cell, sequence->inputs, 20);
  int wrong_count = 0;
  for (int i = 0; i < cell->step_count; i++) {
    double sum = 0.0;
    for (int k = 0; k < cell->output_size; k++) {
      sum += cell->timestamps[i]->output->items[k];
    }

    // A sum that isn't a number is wrong too.
    double error = fabs(sum - 1.0);
    wrong_count += (error <= TOLERANCE) ? 0 : 1;
  }
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  prng_destroy(prng);
  return unit_test_report("the probabilities add up to 1", status == 0 && wrong_count == 0, "20 steps with 12 classes");
}

/** {@inheritdoc} */
int run_lstm_output_unit_tests(void) {
  int failures = 0;
  size_t case_count = sizeof(loss_cases) / sizeof(loss_cases[0]);
  for (size_t i = 0; i < case_count; i++) {
    failures += check_loss(&loss_cases[i]);
  }
  failures += check_class_sum();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
