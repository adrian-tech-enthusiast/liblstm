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
 * @file lstm_cell_unit_tests.c
 * @brief The tests of the cell: its first weights, its passes, its update, and what it refuses.
 */

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_cell.h"
#include "../src/lstm_cell_parameters.h"
#include "lstm_cell_unit_tests.h"
#include "test_log.h"
#include "test_sequence.h"

/**
 * How far a result may be from the one worked out by hand. All of them are near 1.
 */
#define TOLERANCE 1e-15

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 64

/**
 * Give 0, 1/4, 1/2 and 3/4, and then begin again: a generator.
 *
 * @param void *state
 *   How many numbers it gave, an int.
 *
 * @return double
 *   The next number.
 */
static double give_quarters(void *state) {
  int *given_count = state;
  double value = (*given_count % 4) / 4.0;
  *given_count += 1;
  return value;
}

/**
 * Check the starting weights against those worked out by hand.
 *
 * With 1 input and 2 states, a gate has 2 rows and 3 columns, so r = sqrt(6 / 5). The output has 1
 * row and 2 columns, so r = sqrt(6 / 3). The generator's 0, 1/4, 1/2 and 3/4 become -r, -r/2, 0 and
 * r/2.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_starting_weights(void) {
  int given_count = 0;
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, give_quarters, &given_count);
  if (cell == NULL) {
    return unit_test_report("the starting weights", 0, "the cell can be created");
  }
  double gate = 1.0954451150103322;
  double output = 1.4142135623730951;
  const double expected_f[] = {-gate, -gate / 2.0, 0.0, gate / 2.0, -gate, -gate / 2.0};
  const double expected_i[] = {0.0, gate / 2.0, -gate, -gate / 2.0, 0.0, gate / 2.0};
  const double expected_y[] = {-output, -output / 2.0};
  const double ones[] = {1.0, 1.0};
  const double zeros[] = {0.0, 0.0};
  const struct lstm_cell_trainable_params *params = cell->params;
  int failures = 0;
  failures += unit_test_array("the forget gate's weights", params->layers[LSTM_FORGET_GATE].weights->items, expected_f, 6, TOLERANCE);
  failures += unit_test_array("the input gate's weights", params->layers[LSTM_INPUT_GATE].weights->items, expected_i, 6, TOLERANCE);
  failures += unit_test_array("the candidate's weights", params->layers[LSTM_CANDIDATE].weights->items, expected_f, 6, TOLERANCE);
  failures += unit_test_array("the output gate's weights", params->layers[LSTM_OUTPUT_GATE].weights->items, expected_i, 6, TOLERANCE);
  failures += unit_test_array("the output's weights", params->layers[LSTM_CELL_OUTPUT].weights->items, expected_y, 2, TOLERANCE);
  failures += unit_test_identical("the forget gate's bias is 1", params->layers[LSTM_FORGET_GATE].bias->items, ones, 2);
  failures += unit_test_identical("the input gate's bias is 0", params->layers[LSTM_INPUT_GATE].bias->items, zeros, 2);
  failures += unit_test_identical("the candidate's bias is 0", params->layers[LSTM_CANDIDATE].bias->items, zeros, 2);
  failures += unit_test_identical("the output gate's bias is 0", params->layers[LSTM_OUTPUT_GATE].bias->items, zeros, 2);
  failures += unit_test_identical("the output's bias is 0", params->layers[LSTM_CELL_OUTPUT].bias->items, zeros, 1);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Give 0, 1/32, 2/32 and so on, up to 31/32: a generator.
 *
 * @param void *state
 *   How many numbers it gave, an int.
 *
 * @return double
 *   The next number.
 */
static double give_rising_numbers(void *state) {
  int *given_count = state;
  double value = *given_count / 32.0;
  *given_count += 1;
  return value;
}

/**
 * Check the order in which the first weights are drawn: layer after layer, and row after row. A
 * saved seed gives the same cell only when it stays. The cell has the 26 weights of the check
 * above, and the k-th number, k / 32, becomes r * (k / 16 - 1).
 *
 * @return int
 *   The number of failed checks.
 */
static int check_drawing_order(void) {
  static const enum lstm_layer_index order[LSTM_LAYER_COUNT] = {LSTM_FORGET_GATE, LSTM_INPUT_GATE, LSTM_CANDIDATE, LSTM_OUTPUT_GATE, LSTM_CELL_OUTPUT};
  static const char *const names[LSTM_LAYER_COUNT] = {"the forget gate", "the input gate", "the candidate", "the output gate", "the output"};
  int given_count = 0;
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, give_rising_numbers, &given_count);
  if (cell == NULL) {
    return unit_test_report("the order of the first weights", 0, "the cell can be created");
  }
  int failures = 0;
  int number = 0;
  for (int place = 0; place < LSTM_LAYER_COUNT; place++) {
    const struct matrix *weights = cell->params->layers[order[place]].weights;
    double limit = (order[place] == LSTM_CELL_OUTPUT) ? sqrt(2.0) : sqrt(1.2);
    int wrong_count = 0;
    for (int i = 0; i < weights->rows * weights->columns; i++) {
      double expected = limit * ((number / 16.0) - 1.0);
      wrong_count += unit_test_is_close(weights->items[i], expected, TOLERANCE) ? 0 : 1;
      number++;
    }
    failures += unit_test_report("the weights are drawn in the order of the layers", wrong_count == 0, names[place]);
  }
  failures += unit_test_report("the generator", given_count == 26, "it is asked for as many numbers as there are weights");
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check 1,000 drawn weights: all lie between -r and r, and their mean is within five standard
 * errors of 0. The standard deviation of a number that is drawn evenly between -r and r is r /
 * sqrt(3).
 *
 * @return int
 *   The number of failed checks.
 */
static int check_drawn_weights(void) {
  struct prng *prng = prng_create(20);
  const struct lstm_cell_options options = {.input_size = 30, .states_size = 20, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  prng_destroy(prng);
  if (cell == NULL) {
    return unit_test_report("1,000 drawn weights", 0, "the cell can be created");
  }

  // 20 states with 30 inputs and 20 states before the step.
  struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, 0);
  double limit = sqrt(6.0 / 70.0);
  double sum = 0.0;
  double largest = 0.0;
  for (size_t i = 0; i < weights.count; i++) {
    double size = fabs(weights.values[i]);
    largest = fmax(largest, size);
    sum += weights.values[i];
  }
  double count = (double)weights.count;
  double standard_error = limit / sqrt(3.0 * count);
  int failures = unit_test_report("1,000 drawn weights", weights.count == 1000 && largest <= limit, "they lie between -r and r");
  failures += unit_test_report("1,000 drawn weights", largest > 0.99 * limit, "they reach nearly to r");
  double mean_size = fabs(sum / count);
  failures += unit_test_report("1,000 drawn weights", mean_size < 5.0 * standard_error, "their mean is near 0");
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that the gates of a new cell with 50 inputs and 50 states aren't all open or all closed
 * when each input is 1. A sigmoid above 0.99 or below 0.01 is flat, and the cell wouldn't learn.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_starting_gates(void) {
  struct prng *prng = prng_create(21);
  const struct lstm_cell_options options = {.input_size = 50, .states_size = 50, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  prng_destroy(prng);
  struct vector *input = vector_create_with_value(50, 1.0);
  int status = (cell == NULL || input == NULL) ? 1 : lstm_cell_forward(cell, &input, 1);
  int flat_count = 0;
  for (int j = 0; j < 50 && status == 0; j++) {
    const struct lstm_cell_step *step = cell->steps[0];
    double gates[] = {step->forget_gate->items[j], step->input_gate->items[j], step->output_gate->items[j]};
    for (size_t i = 0; i < sizeof(gates) / sizeof(gates[0]); i++) {
      int is_flat = gates[i] > 0.99 || gates[i] < 0.01;
      flat_count += is_flat;
    }
  }
  vector_destroy(input);
  lstm_cell_destroy(cell);
  return unit_test_report("a new cell with 50 inputs of 1", status == 0 && flat_count == 0, "no gate is at the flat end of its sigmoid");
}

/**
 * Check that the same seed gives the same cell, and another seed another one.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_same_seed(void) {
  struct lstm_cell *cells[3] = {NULL, NULL, NULL};
  const uint64_t seeds[] = {30, 30, 31};
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  int is_created = 1;
  for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
    struct prng *prng = prng_create(seeds[i]);
    cells[i] = lstm_cell_create(&options, test_uniform, prng);
    prng_destroy(prng);
    if (cells[i] == NULL) {
      is_created = 0;
    }
  }
  int is_same = is_created != 0 && test_params_are_same(cells[0]->params, cells[1]->params);
  int is_other = is_created != 0 && !test_params_are_same(cells[0]->params, cells[2]->params);
  for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
    lstm_cell_destroy(cells[i]);
  }
  int failures = unit_test_report("the same seed", is_same, "gives the same cell");
  failures += unit_test_report("another seed", is_other, "gives another cell");
  return failures;
}

/**
 * A call of lstm_cell_create() that is refused. Each differs in one thing from a call that is
 * accepted.
 */
struct refused_cell {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The options.
   *
   * @var struct lstm_cell_options options.
   */
  struct lstm_cell_options options;

  /**
   * How the logged reason begins.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The refused calls.
 */
static const struct refused_cell refused_cells[] = {
  {"no input", {.input_size = 0, .states_size = 1, .output_size = 1, .learning_rate = 0.1}, "A cell's sizes"},
  {"no output", {.input_size = 1, .states_size = 1, .output_size = 0, .learning_rate = 0.1}, "A cell's sizes"},
  {"no state", {.input_size = 1, .states_size = 0, .output_size = 1, .learning_rate = 0.1}, "A cell's sizes"},
  {"input_size + states_size is too large for an int", {.input_size = INT_MAX, .states_size = 1, .output_size = 1, .learning_rate = 0.1}, "A cell's sizes"},
  {"options that are only set to zero", {.input_size = 0}, "A cell's sizes"},
  {"a kind of output that isn't in the enum", {.input_size = 1, .states_size = 1, .output_size = 1, .output = (enum lstm_output)3, .learning_rate = 0.1}, "The cell's kind of output"},
  {"a negative learning rate", {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = -0.1}, "A cell's learning rate"},
  {"a learning rate that isn't a number", {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = NAN}, "A cell's learning rate"},
  {"an infinite learning rate", {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = INFINITY}, "A cell's learning rate"},
};

/**
 * Check the refused calls of lstm_cell_create().
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_cells(void) {
  int failures = 0;
  int given_count = 0;
  for (size_t i = 0; i < sizeof(refused_cells) / sizeof(refused_cells[0]); i++) {
    const struct refused_cell *refused = &refused_cells[i];
    struct lstm_cell *cell = lstm_cell_create(&refused->options, give_quarters, &given_count);
    failures += test_log_expect(refused->name, cell == NULL, refused->reason);
    lstm_cell_destroy(cell);
  }

  struct lstm_cell *no_options = lstm_cell_create(NULL, give_quarters, &given_count);
  failures += test_log_expect("no options", no_options == NULL, "A new cell needs its options");
  lstm_cell_destroy(no_options);
  failures += unit_test_report("the refused cells", given_count == 0, "the generator gave no number for them");

  // The largest sum that fits is no reason to refuse. Every request after the first one fails, so
  // the cell never gets that much memory.
  struct allocator_counter *counter = allocator_counter_of_program();
  allocator_counter_fail_from(counter, 2);
  const struct lstm_cell_options largest_options = {.input_size = INT_MAX - 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *largest = lstm_internal_cell_create_zeros(&largest_options);
  allocator_counter_fail_none(counter);
  failures += test_log_expect("input_size + states_size is the largest int", largest == NULL, "There is no memory");
  lstm_cell_destroy(largest);
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *no_generator = lstm_cell_create(&options, NULL, NULL);
  failures += test_log_expect("no generator", no_generator == NULL, "A new cell needs a generator");
  lstm_cell_destroy(no_generator);
  return failures;
}

/**
 * Check that a generator that leaves its range gives no cell. Every weight is drawn, and the last
 * number is asked for like the first one.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_wrong_generators(void) {
  // The gates and the candidate have 1 * 2 weights each, and the output has 1: 9 numbers. The wrong
  // one is the last, and then the first.
  static const double wrong_numbers[] = {NAN, 1.0, -0.25, 5.0, INFINITY};
  static const char *const names[] = {"a generator that gives NaN", "that gives 1", "that gives a negative number", "that gives 5", "that gives an infinity"};
  static const char *const first_names[] = {"a generator whose first number is NaN", "whose first number is 1", "whose first number is negative", "whose first number is 5", "whose first number is an infinity"};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  int failures = 0;
  for (size_t i = 0; i < sizeof(wrong_numbers) / sizeof(wrong_numbers[0]); i++) {
    const double numbers[] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, wrong_numbers[i]};
    struct unit_test_planned_numbers wrong_last = {.numbers = numbers, .count = 9, .given_count = 0};
    struct lstm_cell *cell = lstm_cell_create(&options, unit_test_next_number, &wrong_last);
    failures += test_log_expect(names[i], cell == NULL, "The generator for the first weights gave a number outside");
    lstm_cell_destroy(cell);
    struct unit_test_planned_numbers wrong_first = {.numbers = &numbers[8], .count = 1, .given_count = 0};
    cell = lstm_cell_create(&options, unit_test_next_number, &wrong_first);
    failures += test_log_expect(first_names[i], cell == NULL, "The generator for the first weights gave a number outside");
    lstm_cell_destroy(cell);
  }

  // Nine right numbers are enough.
  const double right_numbers[] = {0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.999, NAN};
  struct unit_test_planned_numbers right = {.numbers = right_numbers, .count = 10, .given_count = 0};
  struct lstm_cell *cell = lstm_cell_create(&options, unit_test_next_number, &right);
  failures += unit_test_report("a generator that gives 9 right numbers", cell != NULL && right.given_count == 9, "it isn't asked for more");
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * What a refused training changes in a training that is accepted.
 */
enum sequence_fault {
  FAULT_NONE,
  FAULT_NO_CELL,
  FAULT_NO_INPUTS,
  FAULT_NO_OUTPUTS,
  FAULT_NO_STEP,
  FAULT_UNKNOWN_KIND,
  FAULT_INPUT_MISSING,
  FAULT_INPUT_LONG,
  FAULT_INPUT_SHORT,
  FAULT_INPUT_NAN,
  FAULT_OUTPUT_LONG,
  FAULT_OUTPUT_SHORT,
  FAULT_OUTPUT_INFINITE,
  FAULT_NO_ANSWER,
  FAULT_YES_ABOVE_ONE,
  FAULT_NO_BELOW_ZERO,
  FAULT_CLASS_SUM,
  FAULT_CLASS_SHARES,
  FAULT_WEIGHT_TOO_LARGE,
  FAULT_LOSS_TOO_LARGE,
  FAULT_GRADIENT_TOO_LARGE,
  FAULT_RATE_TOO_LARGE,
};

/**
 * A training that is refused.
 */
struct refused_training {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The change that makes it wrong.
   *
   * @var enum sequence_fault fault.
   */
  enum sequence_fault fault;

  /**
   * The kind of output.
   *
   * @var enum lstm_output kind.
   */
  enum lstm_output kind;

  /**
   * How the logged reason begins.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The refused trainings.
 */
static const struct refused_training refused_trainings[] = {
  {"no cell", FAULT_NO_CELL, LSTM_OUTPUT_NUMBER, "There is no cell to train"},
  {"no inputs", FAULT_NO_INPUTS, LSTM_OUTPUT_NUMBER, "A sequence needs inputs"},
  {"no step", FAULT_NO_STEP, LSTM_OUTPUT_NUMBER, "A sequence needs inputs"},
  {"an unknown kind of output", FAULT_UNKNOWN_KIND, LSTM_OUTPUT_NUMBER, "The cell's kind of output"},
  {"the last input is missing", FAULT_INPUT_MISSING, LSTM_OUTPUT_NUMBER, "Each step needs a vector"},
  {"the last input is too long", FAULT_INPUT_LONG, LSTM_OUTPUT_NUMBER, "Each step needs a vector"},
  {"the last input is too short", FAULT_INPUT_SHORT, LSTM_OUTPUT_NUMBER, "Each step needs a vector"},
  {"an input isn't a number", FAULT_INPUT_NAN, LSTM_OUTPUT_NUMBER, "An input isn't a finite number"},
  {"no expected outputs", FAULT_NO_OUTPUTS, LSTM_OUTPUT_NUMBER, "There are no expected outputs"},
  {"the last expected output is too long", FAULT_OUTPUT_LONG, LSTM_OUTPUT_NUMBER, "An expected output needs output_size numbers"},
  {"the last expected output is too short", FAULT_OUTPUT_SHORT, LSTM_OUTPUT_NUMBER, "An expected output needs output_size numbers"},
  {"an expected output is infinite", FAULT_OUTPUT_INFINITE, LSTM_OUTPUT_NUMBER, "An expected output isn't finite"},
  {"no step has an expected output", FAULT_NO_ANSWER, LSTM_OUTPUT_NUMBER, "At least one step needs"},
  {"a yes above 1", FAULT_YES_ABOVE_ONE, LSTM_OUTPUT_YES_NO, "An expected output isn't finite"},
  {"a no below 0", FAULT_NO_BELOW_ZERO, LSTM_OUTPUT_YES_NO, "An expected output isn't finite"},
  {"the classes don't add up to 1", FAULT_CLASS_SUM, LSTM_OUTPUT_CLASS, "An expected output isn't finite"},
  {"classes outside of 0 to 1 that add up to 1", FAULT_CLASS_SHARES, LSTM_OUTPUT_CLASS, "An expected output isn't finite"},
  {"weights that are too large", FAULT_WEIGHT_TOO_LARGE, LSTM_OUTPUT_NUMBER, "The output of a step"},
  {"a loss that is too large", FAULT_LOSS_TOO_LARGE, LSTM_OUTPUT_NUMBER, "The loss of a training isn't a finite number"},
  {"a gradient that is too large", FAULT_GRADIENT_TOO_LARGE, LSTM_OUTPUT_NUMBER, "The gradient isn't finite"},
  {"a learning rate that is too large", FAULT_RATE_TOO_LARGE, LSTM_OUTPUT_NUMBER, "An update would make a weight"},
};

/**
 * Replace a vector by a longer or a shorter one.
 *
 * @param struct vector **vector
 *   The vector.
 * @param int difference
 *   How many numbers more it gets.
 */
static void change_length(struct vector **vector, int difference) {
  int capacity = (*vector)->count;
  vector_destroy(*vector);
  *vector = vector_create(capacity + difference);
}

/**
 * Bring one fault into a training.
 *
 * @param enum sequence_fault fault
 *   The fault. Those of the arguments themselves are the caller's work.
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct test_sequence *sequence
 *   The sequence.
 */
static void bring_fault(enum sequence_fault fault, struct lstm_cell *cell, struct test_sequence *sequence) {
  int last = sequence->step_count - 1;
  if (fault == FAULT_UNKNOWN_KIND) {
    cell->output_kind = (enum lstm_output)3;
  } else if (fault == FAULT_INPUT_MISSING) {
    vector_destroy(sequence->inputs[last]);
    sequence->inputs[last] = NULL;
  } else if (fault == FAULT_INPUT_LONG) {
    change_length(&sequence->inputs[last], 1);
  } else if (fault == FAULT_INPUT_SHORT) {
    change_length(&sequence->inputs[last], -1);
  } else if (fault == FAULT_INPUT_NAN) {
    sequence->inputs[last]->items[1] = NAN;
  } else if (fault == FAULT_OUTPUT_LONG) {
    change_length(&sequence->outputs[last], 1);
  } else if (fault == FAULT_OUTPUT_SHORT) {
    change_length(&sequence->outputs[last], -1);
  } else if (fault == FAULT_OUTPUT_INFINITE) {
    sequence->outputs[last]->items[1] = -INFINITY;
  } else if (fault == FAULT_YES_ABOVE_ONE) {
    sequence->outputs[last]->items[1] = 1.0009765625;
  } else if (fault == FAULT_NO_BELOW_ZERO) {
    sequence->outputs[last]->items[1] = -0.0009765625;
  } else if (fault == FAULT_CLASS_SUM) {
    sequence->outputs[last]->items[0] = 0.5;
    sequence->outputs[last]->items[1] = 0.50000001;
  } else if (fault == FAULT_CLASS_SHARES) {
    sequence->outputs[last]->items[0] = 1.5;
    sequence->outputs[last]->items[1] = -0.5;
  } else if (fault == FAULT_WEIGHT_TOO_LARGE) {
    cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1.7e308;
    (void)matrix_fill(cell->params->layers[LSTM_CELL_OUTPUT].weights, 1.7e308);
    (void)vector_fill(cell->params->layers[LSTM_CANDIDATE].bias, 1000.0);
    (void)vector_fill(cell->params->layers[LSTM_INPUT_GATE].bias, 1000.0);
    (void)vector_fill(cell->params->layers[LSTM_OUTPUT_GATE].bias, 1000.0);
  } else if (fault == FAULT_LOSS_TOO_LARGE) {
    cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1e200;
  } else if (fault == FAULT_GRADIENT_TOO_LARGE) {
    // The gates are half open. So an error of 1e10 at an input of 1e300 is too much, and the loss
    // is 1e20 only.
    lstm_internal_parameters_clear(cell->params);
    (void)matrix_fill(cell->params->layers[LSTM_CELL_OUTPUT].weights, 1.0);
    sequence->inputs[last]->items[1] = 1e300;
    sequence->outputs[last]->items[0] = 1e10;
  } else if (fault == FAULT_RATE_TOO_LARGE) {
    cell->learning_rate = 1.7e308;
    cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 100.0;
  } else {
    // The caller brings the others.
  }
}

/**
 * Check one training that is refused: it says why, and no weight changes. Without the fault, the
 * same training is accepted. The cell holds a sequence before the refusal, and none after it.
 *
 * @param const struct refused_training *refused
 *   The training.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_training(const struct refused_training *refused) {
  struct prng *prng = prng_create(40);
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = 2, .output = refused->kind, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct lstm_cell *copy = lstm_cell_create(&options, test_uniform, prng);
  if (cell == NULL || copy == NULL) {
    lstm_cell_destroy(cell);
    lstm_cell_destroy(copy);
    prng_destroy(prng);
    return unit_test_report(refused->name, 0, "the cells can be created");
  }
  struct test_sequence *sequence = test_sequence_create(cell, 3, 0, prng);
  prng_destroy(prng);

  // The training without the fault. test_log_expect() below would see a message of it.
  struct lstm_cell_training_result *accepted = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 3);
  int forward_status = lstm_cell_forward(cell, sequence->inputs, 3);
  int is_accepted = accepted != NULL && forward_status == 0;
  lstm_cell_training_result_destroy(accepted);

  // The fault, and a copy of the weights.
  bring_fault(refused->fault, cell, sequence);
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list copied = lstm_internal_parameters_list(copy->params, index);
    for (size_t i = 0; i < weights.count; i++) {
      copied.values[i] = weights.values[i];
    }
  }
  struct lstm_cell *trained_cell = (refused->fault == FAULT_NO_CELL) ? NULL : cell;
  struct vector **inputs = (refused->fault == FAULT_NO_INPUTS) ? NULL : sequence->inputs;
  struct vector **outputs = (refused->fault == FAULT_NO_OUTPUTS) ? NULL : sequence->outputs;
  struct vector *no_answers[3] = {NULL, NULL, NULL};
  if (refused->fault == FAULT_NO_ANSWER) {
    outputs = no_answers;
  }
  int step_count = (refused->fault == FAULT_NO_STEP) ? 0 : 3;
  struct lstm_cell_training_result *result = lstm_cell_train(trained_cell, inputs, outputs, step_count);
  int failures = test_log_expect(refused->name, is_accepted != 0 && result == NULL, refused->reason);
  int is_same = test_params_are_same(cell->params, copy->params);
  failures += unit_test_report("no weight changes", is_same, refused->name);
  int left_count = (refused->fault == FAULT_NO_CELL) ? 3 : 0;
  failures += unit_test_report("the sequence that the cell holds after a refused training", cell->step_count == left_count, refused->name);
  lstm_cell_training_result_destroy(result);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  lstm_cell_destroy(copy);
  return failures;
}

/**
 * Check the refusals of the other functions: a missing cell or gradient, and a backward pass
 * without a forward pass.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_other_refusals(void) {
  struct prng *prng = prng_create(41);
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 2, 0, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("the other refusals", 0, "the cell and the sequence can be created");
  }
  int reset_status = lstm_cell_reset(NULL);
  int failures = test_log_expect("a reset without a cell", reset_status, "There is no cell");
  int update_status = lstm_cell_update_trainable_params(NULL, cell->gradients);
  failures += test_log_expect("an update without a cell", update_status, "An update needs");
  update_status = lstm_cell_update_trainable_params(cell, NULL);
  failures += test_log_expect("an update without a gradient", update_status, "An update needs");
  const struct lstm_cell_trainable_params *gradients = lstm_cell_backward(NULL, sequence->outputs);
  failures += test_log_expect("a backward pass without a cell", gradients == NULL, "The backward pass needs");
  gradients = lstm_cell_backward(cell, sequence->outputs);
  failures += test_log_expect("a backward pass before a forward pass", gradients == NULL, "The backward pass needs");

  int forward_status = lstm_cell_forward(cell, sequence->inputs, 0);
  failures += test_log_expect("a forward pass without a step", forward_status, "A sequence needs inputs");
  forward_status = lstm_cell_forward(NULL, sequence->inputs, 2);
  failures += test_log_expect("a forward pass without a cell", forward_status, "There is no cell for a sequence");

  // A forward pass that fails leaves no sequence, also when there was one before.
  forward_status = lstm_cell_forward(cell, sequence->inputs, 2);
  gradients = lstm_cell_backward(cell, NULL);
  failures += test_log_expect("a backward pass without expected outputs", gradients == NULL, "There are no expected outputs");
  double weight = cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0];
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = INFINITY;
  int failed_status = lstm_cell_forward(cell, sequence->inputs, 2);
  failures += test_log_expect("a forward pass with an infinite weight", forward_status == 0 && failed_status == 1, "The output of a step");
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = weight;
  gradients = lstm_cell_backward(cell, sequence->outputs);
  failures += test_log_expect("a backward pass after a failed forward pass", gradients == NULL, "The backward pass needs");
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);

  // These do nothing without an object.
  lstm_cell_destroy(NULL);
  lstm_cell_training_result_destroy(NULL);
  lstm_cell_training_result_print(NULL);
  lstm_cell_print(NULL);
  return failures;
}

/**
 * Check that states before the first step that aren't finite are refused, and that a reset and a
 * training repair the cell.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_first_states(void) {
  struct prng *prng = prng_create(61);
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 2, 0, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("the first states that aren't finite", 0, "the cell and the sequence can be created");
  }

  // An infinite cell state alone would give a finite output.
  static const char *const names[] = {"an infinite hidden state before the first step", "a hidden state that isn't a number", "an infinite cell state before the first step", "a cell state that isn't a number"};
  static const char *const repair_names[] = {"an infinite hidden state", "a hidden state of NaN", "an infinite cell state", "a cell state of NaN"};
  static const double wrong_numbers[] = {INFINITY, NAN, -INFINITY, NAN};
  double *const places[] = {cell->steps[0]->hidden_state_before->items, cell->steps[0]->hidden_state_before->items, cell->steps[0]->cell_state_before->items, cell->steps[0]->cell_state_before->items};
  int failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    int first_status = lstm_cell_forward(cell, sequence->inputs, 2);
    places[i][1] = wrong_numbers[i];
    int status = lstm_cell_forward(cell, sequence->inputs, 2);
    failures += test_log_expect(names[i], first_status == 0 && status == 1 && cell->step_count == 0, "A state before the first step isn't a finite number");
    status = lstm_cell_reset(cell);
    status += lstm_cell_forward(cell, sequence->inputs, 2);
    places[i][1] = wrong_numbers[i];
    struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 2);
    failures += unit_test_report(repair_names[i], status == 0 && result != NULL, "a reset repairs it, and so does a training");
    lstm_cell_training_result_destroy(result);
  }
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that a cell and a gradient that are only set to zero are refused, or do nothing, as missing
 * ones.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_empty_structs(void) {
  struct lstm_cell empty = {.input_size = 0};
  const struct lstm_cell_trainable_params empty_gradient = {.layers = {{.weights = NULL, .bias = NULL}}};
  struct vector *vector = vector_create(1);
  struct vector *const vectors[] = {vector};
  int status = lstm_cell_reset(&empty);
  int failures = test_log_expect("a reset of an empty struct", status, "There is no cell to reset");
  status = lstm_cell_forward(&empty, vectors, 1);
  failures += test_log_expect("a forward pass of an empty struct", status, "There is no cell for a sequence");
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(&empty, vectors);
  failures += test_log_expect("a backward pass of an empty struct", gradient == NULL, "The backward pass needs");
  struct lstm_cell_training_result *result = lstm_cell_train(&empty, vectors, vectors, 1);
  failures += test_log_expect("a training of an empty struct", result == NULL, "There is no cell to train");
  status = lstm_cell_update_trainable_params(&empty, &empty_gradient);
  failures += test_log_expect("an update of an empty struct", status, "An update needs");
  lstm_cell_print(&empty);
  lstm_cell_training_result_destroy(result);
  vector_destroy(vector);

  // A real cell with an empty gradient.
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_internal_cell_create_zeros(&options);
  status = lstm_cell_update_trainable_params(cell, &empty_gradient);
  failures += test_log_expect("an update with an empty gradient", status, "An update needs");
  status = lstm_cell_update_trainable_params(&empty, cell->gradients);
  failures += test_log_expect("an update of an empty struct with a real gradient", status, "An update needs");
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that no refused sequence leaves the one before it in the cell: the backward pass would give
 * the gradient of a sequence that the program doesn't mean.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_forgotten_sequence(void) {
  static const char *const names[] = {"a sequence without inputs", "without a step", "with a missing input", "with an input of another length", "with an input that isn't a number", "of an unknown kind of output"};
  static const char *const backward_names[] = {"the backward pass after a sequence without inputs", "after one without a step", "after one with a missing input", "after one with an input of another length", "after one with an input that isn't a number", "after one of an unknown kind of output"};
  static const char *const reasons[] = {"A sequence needs inputs", "A sequence needs inputs", "Each step needs a vector", "Each step needs a vector", "An input isn't a finite number", "The cell's kind of output"};
  struct test_generator generator = {.seed = 44, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *input = vector_create_with_value(1, 0.5);
  struct vector *longer = vector_create(2);
  struct vector *no_number = vector_create_with_value(1, (double)NAN);
  struct vector *const inputs[] = {input, input};
  struct vector *const missing_inputs[] = {input, NULL};
  struct vector *const longer_inputs[] = {input, longer};
  struct vector *const wrong_inputs[] = {input, no_number};
  struct vector *const *const refused[] = {NULL, inputs, missing_inputs, longer_inputs, wrong_inputs, inputs};
  const int step_counts[] = {2, 0, 2, 2, 2, 2};
  int has_vectors = input != NULL && longer != NULL && no_number != NULL;
  int failures = unit_test_report("a sequence that is refused after another one", cell != NULL && has_vectors != 0, "the cell and the vectors can be created");
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]) && cell != NULL; i++) {
    cell->output_kind = LSTM_OUTPUT_NUMBER;
    int right_status = lstm_cell_forward(cell, inputs, 2);
    cell->output_kind = (i == 5) ? (enum lstm_output)-1 : LSTM_OUTPUT_NUMBER;
    int wrong_status = lstm_cell_forward(cell, refused[i], step_counts[i]);
    failures += test_log_expect(names[i], right_status == 0 && wrong_status == 1, reasons[i]);
    cell->output_kind = LSTM_OUTPUT_NUMBER;
    const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, inputs);
    failures += test_log_expect(backward_names[i], gradient == NULL && cell->step_count == 0, "The backward pass needs");
  }
  lstm_cell_destroy(cell);
  vector_destroy(input);
  vector_destroy(longer);
  vector_destroy(no_number);
  return failures;
}

/**
 * Check that the functions of the cell refuse a vector that has a size and no array.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_missing_arrays(void) {
  struct test_generator generator = {.seed = 46, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *number = vector_create_with_value(1, 0.75);
  if (cell == NULL || number == NULL) {
    lstm_cell_destroy(cell);
    vector_destroy(number);
    return unit_test_report("a vector without its array", 0, "the cell can be created");
  }
  struct vector without_array = {.items = NULL, .count = 1};
  struct vector *const sequence[] = {number, number};
  struct vector *const wrong_sequence[] = {number, &without_array};
  int status = lstm_cell_forward(cell, wrong_sequence, 2);
  int failures = test_log_expect("a step whose input has no array", status == 1, "Each step needs a vector");
  struct lstm_cell_training_result *result = lstm_cell_train(cell, wrong_sequence, sequence, 2);
  failures += test_log_expect("a training with an input without its array", result == NULL, "Each step needs a vector");
  lstm_cell_training_result_destroy(result);
  result = lstm_cell_train(cell, sequence, wrong_sequence, 2);
  failures += test_log_expect("a training with an expected output without its array", result == NULL, "An expected output needs output_size numbers");
  lstm_cell_training_result_destroy(result);
  status = lstm_cell_forward(cell, sequence, 2);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, wrong_sequence);
  failures += test_log_expect("a backward pass with an expected output without its array", status == 0 && gradient == NULL, "An expected output needs output_size numbers");
  lstm_cell_destroy(cell);
  vector_destroy(number);
  return failures;
}

/**
 * Check that the steps of a sequence belong to the weights that they were computed with: after an
 * update or a training, the backward pass needs a new forward pass, and after a refused update it
 * doesn't.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_backward_after_update(void) {
  struct test_generator generator = {.seed = 45, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *number = vector_create_with_value(1, 0.75);
  struct vector *const sequence[] = {number, number, number};
  if (cell == NULL || number == NULL) {
    lstm_cell_destroy(cell);
    vector_destroy(number);
    return unit_test_report("a backward pass after an update", 0, "the cell can be created");
  }
  int status = lstm_cell_forward(cell, sequence, 3);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, sequence);
  double first = (gradient == NULL) ? 0.0 : gradient->layers[LSTM_CELL_OUTPUT].bias->items[0];

  // Refused updates leave the weights and the sequence as they are.
  static const double wrong_rates[] = {-1.0, NAN, INFINITY};
  static const char *const names[] = {"an update with a negative learning rate", "with a learning rate that isn't a number", "with an infinite learning rate"};
  int failures = 0;
  for (size_t i = 0; i < sizeof(wrong_rates) / sizeof(wrong_rates[0]); i++) {
    cell->learning_rate = wrong_rates[i];
    int update_status = lstm_cell_update_trainable_params(cell, cell->gradients);
    failures += test_log_expect(names[i], update_status, "A cell's learning rate must be");
  }
  cell->learning_rate = 0.5;
  gradient = lstm_cell_backward(cell, sequence);
  double again = (gradient == NULL) ? 0.0 : gradient->layers[LSTM_CELL_OUTPUT].bias->items[0];
  failures += unit_test_report("a backward pass after refused updates", status == 0 && first != 0.0 && again == first, "it gives the same gradient again");

  // An update that is done.
  status = lstm_cell_update_trainable_params(cell, cell->gradients);
  gradient = lstm_cell_backward(cell, sequence);
  failures += test_log_expect("a backward pass after an update", status == 0 && gradient == NULL, "The backward pass needs a cell that has run a sequence since");
  status = lstm_cell_forward(cell, sequence, 3);
  gradient = lstm_cell_backward(cell, sequence);
  double new = (gradient == NULL) ? 0.0 : gradient->layers[LSTM_CELL_OUTPUT].bias->items[0];
  failures += unit_test_report("a backward pass after a new forward pass", status == 0 && new != 0.0 && new != first, "it gives the gradient of the new weights");

  // A training is an update too.
  struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence, sequence, 3);
  gradient = lstm_cell_backward(cell, sequence);
  failures += test_log_expect("a backward pass after a training", result != NULL && gradient == NULL, "The backward pass needs");
  lstm_cell_training_result_destroy(result);
  lstm_cell_destroy(cell);
  vector_destroy(number);
  return failures;
}

/**
 * Check that the backward pass gives finite numbers or nothing, and that the cell learns
 * afterwards.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_gradient(void) {
  struct test_generator generator = {.seed = 46, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 2, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *input = vector_create_with_value(1, 0.75);
  struct vector *expected = vector_create(2);
  if (cell == NULL || input == NULL || expected == NULL) {
    lstm_cell_destroy(cell);
    vector_destroy(input);
    vector_destroy(expected);
    return unit_test_report("a gradient that isn't finite", 0, "the cell can be created");
  }
  struct vector *const inputs[] = {input};
  struct vector *const outputs[] = {expected};

  // The gradient is the difference: 2 * (raw - 1e308) / 2. Three times 1e308 are too much.
  expected->items[1] = 1e308;
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[1] = -1e308;
  int status = lstm_cell_forward(cell, inputs, 1);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, outputs);
  int failures = test_log_expect("an answer whose gradient is infinite", status == 0 && gradient == NULL, "The gradient isn't finite");
  expected->items[1] = 0.0;
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[1] = 0.0;
  status = lstm_cell_forward(cell, inputs, 1);
  gradient = lstm_cell_backward(cell, outputs);
  failures += unit_test_report("the next gradient", status == 0 && gradient != NULL, "it is there again");

  // The error of a step is written, so it can't be what is expected of the step.
  cell->output_kind = LSTM_OUTPUT_CLASS;
  status = lstm_cell_forward(cell, inputs, 1);
  cell->steps[0]->error->items[0] = 0.75;
  cell->steps[0]->error->items[1] = 0.25;
  struct vector *const own_outputs[] = {cell->steps[0]->error};
  gradient = lstm_cell_backward(cell, own_outputs);
  failures += test_log_expect("the error of a step as its expected output", status == 0 && gradient == NULL, "An expected output is the error of a step");

  // Each call looks at the setting that it uses.
  cell->output_kind = (enum lstm_output)3;
  gradient = lstm_cell_backward(cell, outputs);
  failures += test_log_expect("a backward pass of an unknown kind of output", gradient == NULL, "The cell's kind of output");
  lstm_cell_destroy(cell);
  vector_destroy(input);
  vector_destroy(expected);
  return failures;
}

/**
 * A gradient in which one number alone is infinite, and where it stands.
 */
struct infinite_number_case {

  /**
   * The case, for the line of the test.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * How many numbers each input has.
   *
   * @var int input_size.
   */
  int input_size;

  /**
   * The last number of each input. The others are 0.
   *
   * @var double last_input.
   */
  double last_input;

  /**
   * What is expected of each step.
   *
   * @var double expected_output.
   */
  double expected_output;
};

/**
 * Check that a gradient is refused when a single number of it is infinite.
 *
 * The input gate and the output gate are open, the forget gate is closed, and every other number of
 * the cell is 0 but for the output's weight. So each of the two steps adds -4 times the expected
 * output to the bias of the candidate, the same times an input to the weight of that input, and 0
 * to everything else in the gates.
 *
 * @param const struct infinite_number_case *test
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_one_infinite_number(const struct infinite_number_case *test) {
  struct test_generator generator = {.seed = 47, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = test->input_size, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *input = vector_create(test->input_size);
  struct vector *expected = vector_create_with_value(1, test->expected_output);
  if (cell == NULL || input == NULL || expected == NULL) {
    lstm_cell_destroy(cell);
    vector_destroy(input);
    vector_destroy(expected);
    return unit_test_report(test->name, 0, "the cell can be created");
  }
  lstm_internal_parameters_clear(cell->params);
  cell->params->layers[LSTM_INPUT_GATE].bias->items[0] = 40.0;
  cell->params->layers[LSTM_OUTPUT_GATE].bias->items[0] = 40.0;
  cell->params->layers[LSTM_FORGET_GATE].bias->items[0] = -800.0;
  cell->params->layers[LSTM_CELL_OUTPUT].weights->items[0] = 4.0;
  input->items[test->input_size - 1] = test->last_input;
  struct vector *const inputs[] = {input, input};
  struct vector *const outputs[] = {expected, expected};
  int status = lstm_cell_forward(cell, inputs, 2);
  const struct lstm_cell_trainable_params *gradient = lstm_cell_backward(cell, outputs);
  int failures = test_log_expect(test->name, status == 0 && gradient == NULL, "The gradient isn't finite");
  int infinite_count = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list list = lstm_internal_parameters_list(cell->gradients, index);
    for (size_t i = 0; i < list.count; i++) {
      infinite_count += isfinite(list.values[i]) ? 0 : 1;
    }
  }
  failures += unit_test_report(test->name, infinite_count == 1, "all the others are finite");
  lstm_cell_destroy(cell);
  vector_destroy(input);
  vector_destroy(expected);
  return failures;
}

/**
 * Check a gradient with one infinite number: the only number of a list, and one behind the first of
 * a list.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_numbers(void) {
  static const struct infinite_number_case tests[] = {
    // The bias of the candidate gets 1.6e308 twice.
    {"a gradient with an infinite bias", 1, 0.0, -4e307},

    // The bias gets 8e307 twice, which is finite, and the weight of the second input twice as much.
    {"a gradient with an infinite second weight", 2, 2.0, -2e307},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failures += check_one_infinite_number(&tests[i]);
  }
  return failures;
}

/**
 * Check that the vectors of the cell itself can be the next inputs: the sequence reads what stands
 * in them at the call, and not what the first steps write there.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_own_vectors_as_inputs(void) {
  struct test_generator generator = {.seed = 47, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 2, .output_size = 2, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  struct vector *input = vector_create_with_value(2, 0.75);
  struct vector *const first_inputs[] = {input, input, input};
  int status = (cell == NULL || input == NULL) ? 1 : lstm_cell_forward(cell, first_inputs, 3);
  struct vector *output = (status == 0) ? vector_clone(cell->steps[0]->output) : NULL;
  struct vector *state = (status == 0) ? vector_clone(cell->steps[1]->hidden_state_after) : NULL;
  struct vector *expected = NULL;
  if (output != NULL && state != NULL) {
    // First the cell's own vectors, and then the copies of what stood there.
    struct vector *const own_inputs[] = {input, cell->steps[0]->output, cell->steps[1]->hidden_state_after};
    status = lstm_cell_forward(cell, own_inputs, 3);
    expected = vector_clone(cell->steps[2]->output);
    struct vector *const copied_inputs[] = {input, output, state};
    status += lstm_cell_forward(cell, copied_inputs, 3);
  }
  int failures = unit_test_report("the cell's own vectors as inputs", status == 0 && expected != NULL, "the sequences run");
  if (expected != NULL) {
    failures += unit_test_identical("the cell's own vectors as inputs give what copies of them give", expected->items, cell->steps[2]->output->items, 2);
  }
  vector_destroy(expected);
  vector_destroy(output);
  vector_destroy(state);
  vector_destroy(input);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check that an update refuses the gradient of a cell of other sizes, larger ones and smaller ones.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_other_sizes(void) {
  static const int sizes[][3] = {{3, 2, 3}, {1, 2, 3}, {2, 3, 3}, {2, 1, 3}, {2, 2, 4}, {2, 2, 2}};
  static const char *const names[] = {"the gradient of a cell with more inputs", "with fewer inputs", "with more outputs", "with fewer outputs", "with more states", "with fewer states"};
  struct prng *prng = prng_create(60);
  struct prng *same_prng = prng_create(60);
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = 2, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct lstm_cell *untouched = lstm_cell_create(&options, test_uniform, same_prng);
  int failures = unit_test_report("the gradient of another cell", cell != NULL && untouched != NULL, "the cells can be created");
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]) && failures == 0; i++) {
    const struct lstm_cell_options other_options = {.input_size = sizes[i][0], .states_size = sizes[i][2], .output_size = sizes[i][1], .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
    struct lstm_cell *other = lstm_cell_create(&other_options, test_uniform, prng);
    int status = (other == NULL) ? 0 : lstm_cell_update_trainable_params(cell, other->params);
    failures += test_log_expect(names[i], status, "The gradient comes from a cell of other sizes");
    lstm_cell_destroy(other);
  }

  // The parameters of a cell of the same sizes can be a gradient.
  int is_same = failures == 0 && test_params_are_same(cell->params, untouched->params);
  int status = (is_same != 0) ? lstm_cell_update_trainable_params(cell, untouched->params) : 1;
  failures += unit_test_report("the gradient of another cell", status == 0, "it is taken when the sizes are the same, and no refusal changed a weight");
  lstm_cell_destroy(cell);
  lstm_cell_destroy(untouched);
  prng_destroy(prng);
  prng_destroy(same_prng);
  return failures;
}

/**
 * Check that the steps are used again: a cell with room for one step and one with room for all give
 * the same weights, bit for bit, after sequences that get longer and shorter.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_reused_steps(void) {
  const int step_counts[] = {3, 7, 2, 7, 1};
  const int first_answers[] = {0, 5, 0, 0, 0};
  struct prng *prng = prng_create(50);
  struct prng *same_prng = prng_create(50);
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = 2, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  struct lstm_cell *small = lstm_cell_create(&options, test_uniform, prng);
  struct lstm_cell *large = lstm_cell_create(&options, test_uniform, same_prng);
  int is_right = small != NULL && large != NULL && lstm_internal_cell_reserve_steps(large, 7) == 0;
  for (size_t i = 0; i < sizeof(step_counts) / sizeof(step_counts[0]) && is_right != 0; i++) {
    struct test_sequence *sequence = test_sequence_create(small, step_counts[i], first_answers[i], prng);
    struct lstm_cell_training_result *first = lstm_cell_train(small, sequence->inputs, sequence->outputs, step_counts[i]);
    struct lstm_cell_training_result *second = lstm_cell_train(large, sequence->inputs, sequence->outputs, step_counts[i]);
    is_right = first != NULL && second != NULL && test_params_are_same(small->params, large->params);
    lstm_cell_training_result_destroy(first);
    lstm_cell_training_result_destroy(second);
    test_sequence_destroy(sequence);
  }
  int failures = unit_test_report("sequences of 3, 7, 2, 7 and 1 steps", is_right, "the cell's room for steps changes no weight");
  failures += unit_test_report("the cell has the longest sequence's steps", is_right != 0 && small->step_capacity == 7, "and no more");
  lstm_cell_destroy(small);
  lstm_cell_destroy(large);
  prng_destroy(prng);
  prng_destroy(same_prng);
  return failures;
}

/**
 * Give a cell with two states a memory from before its first step.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 */
static void set_first_states(const struct lstm_cell *cell) {
  const struct lstm_cell_step *first = cell->steps[0];
  first->hidden_state_before->items[0] = 0.5;
  first->hidden_state_before->items[1] = 0.25;
  first->cell_state_before->items[0] = -0.75;
  first->cell_state_before->items[1] = 0.5;
}

/**
 * Check that a sequence starts from the states before the first step, and that a reset and a
 * training make them zero.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_first_states(void) {
  struct prng *prng = prng_create(60);
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 2, 0, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("the first states", 0, "the cell and the sequence can be created");
  }
  int status = lstm_cell_forward(cell, sequence->inputs, 2);
  double without_memory = cell->steps[1]->output->items[0];
  set_first_states(cell);
  status += lstm_cell_forward(cell, sequence->inputs, 2);
  double with_memory = cell->steps[1]->output->items[0];
  status += lstm_cell_reset(cell);
  status += lstm_cell_forward(cell, sequence->inputs, 2);
  double after_reset = cell->steps[1]->output->items[0];

  // A training runs the sequence with the weights from before its update.
  set_first_states(cell);
  struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 2);
  double in_training = cell->steps[1]->output->items[0];
  int is_trained = (result != NULL);
  lstm_cell_training_result_destroy(result);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  int failures = unit_test_report("the first states", status == 0 && with_memory != without_memory, "the sequence starts from them");
  int is_same = unit_test_is_same_number(after_reset, without_memory);
  failures += unit_test_report("a reset", status == 0 && is_same != 0, "makes them zero");
  is_same = unit_test_is_same_number(in_training, without_memory);
  failures += unit_test_report("a training", is_trained != 0 && is_same != 0, "makes them zero");
  return failures;
}

/**
 * Check that a training subtracts the gradient times the learning rate, and that the loss falls.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_training(void) {
  struct prng *prng = prng_create(70);
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 4, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.25};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 4, 1, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("a training", 0, "the cell and the sequence can be created");
  }

  // One number of each block. The gradient stays in the cell after the update.
  double before[LSTM_LIST_COUNT];
  double expected[LSTM_LIST_COUNT];
  double after[LSTM_LIST_COUNT];
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    before[index] = lstm_internal_parameters_list(cell->params, index).values[0];
  }
  struct lstm_cell_training_result *first = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 4);
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    double gradient = lstm_internal_parameters_list(cell->gradients, index).values[0];
    expected[index] = before[index] - (0.25 * gradient);
    after[index] = lstm_internal_parameters_list(cell->params, index).values[0];
  }
  int failures = unit_test_identical("a weight is the old one minus the gradient times the learning rate", after, expected, LSTM_LIST_COUNT);

  // Three random numbers are easy to learn by heart. The first step has no answer, and doesn't
  // count.
  struct lstm_cell_training_result *last = NULL;
  for (int i = 0; i < 2000; i++) {
    lstm_cell_training_result_destroy(last);
    last = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 4);
  }
  double first_loss = (first == NULL) ? (double)NAN : first->loss;
  double last_loss = (last == NULL) ? (double)NAN : last->loss;
  double last_accuracy = (last == NULL) ? (double)NAN : last->accuracy;
  printf("  The loss was %g, and is %g after 2,000 trainings.\n", first_loss, last_loss);
  failures += unit_test_report("2,000 trainings with one sequence", first_loss > 0.1 && last_loss < 1e-6 && last_accuracy > 0.99, "the cell knows it by heart");
  lstm_cell_training_result_destroy(first);
  lstm_cell_training_result_destroy(last);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check updates at the end of the range of a double, for the last number of each layer's weights
 * and of its bias.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_update_range(void) {
  struct test_generator generator = {.seed = 43, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 1.0};
  struct lstm_cell *cell = lstm_cell_create(&options, test_generator_next, &generator);
  if (cell == NULL) {
    return unit_test_report("an update at the end of the range", 0, "the cell can be created");
  }
  int failures = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list gradient = lstm_internal_parameters_list(cell->gradients, index);
    double *weight = &weights.values[weights.count - 1];
    double *slope = &gradient.values[gradient.count - 1];
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "list %d of the weights and biases", index);

    // 1.5e308 + 1.5e308 is too large for a double.
    *weight = 1.5e308;
    *slope = -1.5e308;
    int status = lstm_cell_update_trainable_params(cell, cell->gradients);
    failures += test_log_expect(name, status, "An update would make a weight");
    failures += unit_test_report("an update over the end of the range leaves the weight", *weight == 1.5e308, name);

    // 1.5e308 - 1.5e308 is 0.
    *slope = 1.5e308;
    status = lstm_cell_update_trainable_params(cell, cell->gradients);
    failures += unit_test_report("an update from the end of the range is done", status == 0 && *weight == 0.0, name);
    *slope = 0.0;
  }
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check the mean over several answers. With weights of 0 the cell always says 0.5, which is a yes.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_mean_of_answers(void) {
  const struct lstm_cell_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_YES_NO, .learning_rate = 0.0};
  struct lstm_cell *cell = lstm_internal_cell_create_zeros(&options);
  struct vector *input = vector_create(1);
  struct vector *yes = vector_create_with_value(1, 1.0);
  struct vector *no = vector_create(1);
  struct lstm_cell_training_result *result = NULL;
  if (cell != NULL && input != NULL) {
    // Three of the four answers are a yes, and one step has none.
    struct vector *const inputs[] = {input, input, input, input, input};
    struct vector *const outputs[] = {yes, no, NULL, yes, yes};
    result = lstm_cell_train(cell, inputs, outputs, 5);
  }
  int failures = unit_test_report("four answers in five steps", result != NULL, "the training works");
  if (result != NULL) {
    failures += unit_test_value("the accuracy of four answers", result->accuracy, 0.75, 0.0);
    failures += unit_test_value("the loss of four answers", result->loss, 0.69314718055994531, 1e-15);
  }
  lstm_cell_training_result_destroy(result);
  vector_destroy(input);
  vector_destroy(yes);
  vector_destroy(no);
  lstm_cell_destroy(cell);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_cell_unit_tests(void) {
  int failures = check_starting_weights();
  failures += check_drawing_order();
  failures += check_drawn_weights();
  failures += check_starting_gates();
  failures += check_same_seed();
  failures += check_reused_steps();
  failures += check_first_states();
  failures += check_training();
  failures += check_mean_of_answers();
  if (test_log_start() != 0) {
    return EXIT_FAILURE;
  }
  failures += check_refused_cells();
  for (size_t i = 0; i < sizeof(refused_trainings) / sizeof(refused_trainings[0]); i++) {
    failures += check_refused_training(&refused_trainings[i]);
  }
  failures += check_wrong_generators();
  failures += check_other_refusals();
  failures += check_infinite_first_states();
  failures += check_empty_structs();
  failures += check_forgotten_sequence();
  failures += check_missing_arrays();
  failures += check_backward_after_update();
  failures += check_infinite_gradient();
  failures += check_infinite_numbers();
  failures += check_own_vectors_as_inputs();
  failures += check_other_sizes();
  failures += check_update_range();
  test_log_stop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
