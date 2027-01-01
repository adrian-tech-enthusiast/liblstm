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
 * @file first_weights_unit_tests.c
 * @brief The tests of the weights that a new cell, model or pair starts with.
 *
 * A layer with n rows and m columns draws its weights between -r and r, with r = sqrt(6 / (n + m)).
 * Its bias is 0, and that of the forget gate 1.
 */

#include <math.h>
#include <stdbool.h>
#include <num.h>
#include <test.h>
#include <test_numbers.h>
#include "first_weights_unit_tests.h"
#include "samples.h"

/**
 * How far a weight may be from the one that the formula gives.
 */
#define TOLERANCE 1e-15

/**
 * A model with one input, two states and one output. A gate has 2 rows and 3 columns, and the
 * output 1 row and 2 columns. So it has 26 weights.
 */
static const struct lstm_model_options small_options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.1, .gradient_limit = 1.0};

/**
 * Give 0, 1/4, 1/2 and 3/4, and then begin again: a generator.
 *
 * @param void *context
 *   How many numbers it gave, a size_t.
 *
 * @return double
 *   The next number.
 */
static double give_quarters(void *context) {
  size_t *given_count = context;
  double value = (double)(*given_count % 4) / 4.0;
  *given_count += 1;
  return value;
}

/**
 * Give 0, 1/32, 2/32 and so on: a generator whose numbers say which one they are.
 *
 * @param void *context
 *   How many numbers it gave, a size_t.
 *
 * @return double
 *   The next number.
 */
static double give_rising_numbers(void *context) {
  size_t *given_count = context;
  double value = (double)*given_count / 32.0;
  *given_count += 1;
  return value;
}

/**
 * Check every weight and every bias of a small model.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_starting_weights(void) {
  size_t given_count = 0;
  struct lstm_model *model = NULL;
  enum lstm_status status = lstm_model_create(&small_options, give_quarters, &given_count, &model);
  size_t failures = sample_check_status("the starting weights: the status", status, LSTM_OK);
  failures += unit_test_report("the starting weights", "there is a model", model != NULL);
  if (model == NULL) {
    return failures;
  }
  double gate = 1.0954451150103322;
  double output = 1.4142135623730951;
  const double expected[] = {
    -gate, -gate / 2.0, 0.0, gate / 2.0, -gate, -gate / 2.0,
    1.0, 1.0,
    0.0, gate / 2.0, -gate, -gate / 2.0, 0.0, gate / 2.0,
    0.0, 0.0,
    -gate, -gate / 2.0, 0.0, gate / 2.0, -gate, -gate / 2.0,
    0.0, 0.0,
    0.0, gate / 2.0, -gate, -gate / 2.0, 0.0, gate / 2.0,
    0.0, 0.0,
    -output, -output / 2.0,
    0.0,
  };
  const struct sample_numbers weights = sample_model_weights(model);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  failures += unit_test_size("the starting weights: their number", weights.count, sizeof(expected) / sizeof(expected[0]));
  failures += unit_test_close_array("the starting weights", tolerance, weights.items, expected, weights.count);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Check which weight gets which number of the generator.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_drawing_order(void) {
  static const char *const names[] = {"cell, forget gate, weight", "cell, input gate, weight", "cell, candidate, weight", "cell, output gate, weight", "output, weight"};
  size_t given_count = 0;
  struct lstm_model *model = NULL;
  enum lstm_status status = lstm_model_create(&small_options, give_rising_numbers, &given_count, &model);
  size_t failures = sample_check_status("the order of the first weights: the status", status, LSTM_OK);
  failures += unit_test_report("the order of the first weights", "there is a model", model != NULL);
  if (model == NULL) {
    return failures;
  }
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  size_t number = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    const struct parameter_block block = sample_model_block(model, names[i]);
    double limit = (i == 4) ? sqrt(2.0) : sqrt(1.2);
    size_t wrong_count = 0;
    for (size_t j = 0; j < block.count; j++) {
      double expected = limit * (((double)number / 16.0) - 1.0);
      wrong_count += unit_test_is_close(tolerance, block.values[j], expected) ? 0 : 1;
      number++;
    }
    failures += unit_test_report("the weights are drawn in the order of the blocks", names[i], block.count > 0 && wrong_count == 0);
  }
  failures += unit_test_size("the generator is asked for as many numbers as there are weights", given_count, 26);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Check that drawn weights lie between -r and r, reach nearly to both, and have the mean 0.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_drawn_weights(void) {
  // 20 states with 30 inputs and 20 states before the step.
  const struct lstm_cell_shape shape = {.input_size = 30, .states_size = 20};
  struct lstm_cell *cell = sample_create_cell(&shape, 20);
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_cell_list_parameters(cell, blocks, SAMPLE_MOST_BLOCKS);
  size_t failures = unit_test_size("a cell has 8 blocks", block_count, 8);
  if (block_count == 0) {
    return failures;
  }
  failures += unit_test_size("20 states with 30 inputs: the weights of a gate", blocks[0].count, 1000);
  double limit = sqrt(6.0 / 70.0);
  double largest = 0.0;
  for (size_t i = 0; i < blocks[0].count; i++) {
    double size = fabs(blocks[0].values[i]);
    largest = fmax(largest, size);
  }
  double count = (double)blocks[0].count;
  double sum = num_sum(blocks[0].values, blocks[0].count);
  double standard_error = limit / sqrt(3.0 * count);
  double mean_size = fabs(sum / count);
  failures += unit_test_report("1,000 drawn weights", "they lie between -r and r", largest <= limit);
  failures += unit_test_report("1,000 drawn weights", "they reach nearly to r", largest > 0.99 * limit);
  failures += unit_test_report("1,000 drawn weights", "their mean is near 0", mean_size < 5.0 * standard_error);
  lstm_cell_destroy(&cell);
  return failures;
}

/**
 * Check that no gate of a new cell is almost shut or almost open, where it would hardly learn.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_starting_gates(void) {
  static const enum lstm_step_part gates[] = {LSTM_STEP_FORGET_GATE, LSTM_STEP_INPUT_GATE, LSTM_STEP_OUTPUT_GATE};
  const struct lstm_cell_shape shape = {.input_size = 50, .states_size = 50};
  struct lstm_cell *cell = sample_create_cell(&shape, 21);
  double ones[50];
  num_fill(1.0, ones, 50);
  const struct matrix input = {.items = ones, .row_count = 1, .column_count = 50};
  const struct lstm_forward_pass pass = {.input = &input};
  enum lstm_status status = lstm_cell_forward(cell, &pass);
  size_t flat_count = 0;
  for (size_t i = 0; i < sizeof(gates) / sizeof(gates[0]) && status == LSTM_OK; i++) {
    const double *values = lstm_cell_view_step(cell, gates[i], 0);
    for (size_t j = 0; j < 50; j++) {
      bool is_flat = (values[j] > 0.99 || values[j] < 0.01);
      flat_count += is_flat ? 1 : 0;
    }
  }
  lstm_cell_destroy(&cell);
  size_t failures = sample_check_status("a new cell with 50 inputs of 1: the status", status, LSTM_OK);
  return failures + unit_test_size("a new cell with 50 inputs of 1: the gates at the flat end of their sigmoid", flat_count, 0);
}

/**
 * Check that the same seed gives the same model, and another seed another one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_same_seed(void) {
  struct lstm_model *first = sample_create_model(&small_options, 30);
  struct lstm_model *second = sample_create_model(&small_options, 30);
  struct lstm_model *other = sample_create_model(&small_options, 31);
  const struct sample_numbers first_weights = sample_model_weights(first);
  const struct sample_numbers second_weights = sample_model_weights(second);
  const struct sample_numbers other_weights = sample_model_weights(other);
  bool is_same = sample_are_same(&first_weights, &second_weights);
  bool is_other = (other_weights.count > 0 && !sample_are_same(&first_weights, &other_weights));
  lstm_model_destroy(&first);
  lstm_model_destroy(&second);
  lstm_model_destroy(&other);
  size_t failures = unit_test_report("the same seed", "gives the same model", is_same);
  return failures + unit_test_report("another seed", "gives another model", is_other);
}

/**
 * Check that a pair draws the weights of its encoder first, and then those of its decoder and its
 * output, as a cell and a model do alone.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_pair_order(void) {
  const struct lstm_pair_options pair_options = {.input_size = 2, .states_size = 3, .class_count = 4, .learning_rates = {.encoder = 0.1, .decoder = 0.1}, .gradient_limit = 1.0};
  const struct lstm_cell_shape encoder_shape = {.input_size = 2, .states_size = 3};
  const struct lstm_model_options decoder_options = {.input_size = 4, .states_size = 3, .output_size = 4, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.1, .gradient_limit = 1.0};
  struct lstm_pair *pair = sample_create_pair(&pair_options, 12);
  struct prng prng = prng_start(12);
  struct lstm_cell *encoder = NULL;
  struct lstm_model *decoder = NULL;
  enum lstm_status encoder_status = lstm_cell_create(&encoder_shape, prng_uniform, &prng, &encoder);
  enum lstm_status decoder_status = lstm_model_create(&decoder_options, prng_uniform, &prng, &decoder);
  size_t failures = unit_test_report("an encoder and a decoder alone", "they are created", encoder_status == LSTM_OK && decoder_status == LSTM_OK);
  struct parameter_block blocks[8];
  size_t block_count = lstm_cell_list_parameters(encoder, blocks, 8);
  const struct sample_numbers pair_weights = sample_pair_weights(pair);
  const struct sample_numbers decoder_weights = sample_model_weights(decoder);
  size_t first = 0;
  bool is_encoder_same = (block_count == 8);
  for (size_t i = 0; i < block_count; i++) {
    is_encoder_same = is_encoder_same && unit_test_are_same_numbers(&pair_weights.items[first], blocks[i].values, blocks[i].count);
    first += blocks[i].count;
  }
  failures += unit_test_report("the first weights of a pair", "the encoder draws first", is_encoder_same);
  failures += unit_test_size("the first weights of a pair: their number", pair_weights.count, first + decoder_weights.count);
  failures += unit_test_identical("the first weights of a pair: the decoder draws after the encoder", &pair_weights.items[first], decoder_weights.items, decoder_weights.count);
  lstm_pair_destroy(&pair);
  lstm_cell_destroy(&encoder);
  lstm_model_destroy(&decoder);
  return failures;
}

/**
 * Create a cell, a model and a pair with a generator that gives a wrong number.
 *
 * @param const double *numbers
 *   What the generator gives.
 * @param size_t count
 *   How many numbers it has. The last one is wrong.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t refuse_numbers(const double *numbers, size_t count) {
  const struct lstm_cell_shape shape = {.input_size = 1, .states_size = 1};
  const struct lstm_model_options model_options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER};
  const struct lstm_pair_options pair_options = {.input_size = 1, .states_size = 1, .class_count = 1};
  struct unit_test_planned_numbers cell_numbers = {.numbers = numbers, .count = count, .given_count = 0};
  struct unit_test_planned_numbers model_numbers = cell_numbers;
  struct unit_test_planned_numbers pair_numbers = cell_numbers;
  struct lstm_cell *cell = NULL;
  struct lstm_model *model = NULL;
  struct lstm_pair *pair = NULL;
  enum lstm_status cell_status = lstm_cell_create(&shape, unit_test_next_number, &cell_numbers, &cell);
  enum lstm_status model_status = lstm_model_create(&model_options, unit_test_next_number, &model_numbers, &model);
  enum lstm_status pair_status = lstm_pair_create(&pair_options, unit_test_next_number, &pair_numbers, &pair);
  size_t failures = sample_check_status("the status of a cell", cell_status, LSTM_CALLBACK_FAILED);
  failures += sample_check_status("the status of a model", model_status, LSTM_CALLBACK_FAILED);
  failures += sample_check_status("the status of a pair", pair_status, LSTM_CALLBACK_FAILED);
  failures += unit_test_null("the cell", cell);
  failures += unit_test_null("the model", model);
  failures += unit_test_null("the pair", pair);
  return failures;
}

/**
 * Check what happens with a generator that gives a number outside of 0 to below 1.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_generators(void) {
  // The gates and the candidate have 1 * 2 weights each: 8 numbers. Then the output of the model
  // has 1. The pair has 8 for its encoder too, and its decoder follows.
  static const double wrong_numbers[] = {NAN, 1.0, -0.25, 5.0, INFINITY};
  static const char *const names[] = {"a generator that gives NaN", "a generator that gives 1", "a generator that gives a negative number", "a generator that gives 5", "a generator that gives an infinity"};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(wrong_numbers) / sizeof(wrong_numbers[0]); i++) {
    const double numbers[] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, wrong_numbers[i]};
    sample_begin_case(names[i], "as its first number");
    failures += refuse_numbers(&numbers[7], 1);
    unit_test_end_case();
    sample_begin_case(names[i], "as its eighth number");
    failures += refuse_numbers(numbers, 8);
    unit_test_end_case();
  }

  // The ninth number is that of a model's output, and nine right ones are enough.
  const double last_numbers[] = {0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.999, NAN};
  const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER};
  struct unit_test_planned_numbers right = {.numbers = last_numbers, .count = 10, .given_count = 0};
  struct unit_test_planned_numbers wrong = {.numbers = &last_numbers[1], .count = 9, .given_count = 0};
  struct lstm_model *model = NULL;
  enum lstm_status status = lstm_model_create(&options, unit_test_next_number, &right, &model);
  failures += sample_check_status("a generator with 9 right numbers: the status", status, LSTM_OK);
  failures += unit_test_size("a generator with 9 right numbers isn't asked for more", right.given_count, 9);
  lstm_model_destroy(&model);
  status = lstm_model_create(&options, unit_test_next_number, &wrong, &model);
  failures += sample_check_status("a generator whose ninth number is NaN: the status", status, LSTM_CALLBACK_FAILED);
  failures += unit_test_null("a generator whose ninth number is NaN: the model", model);
  return failures;
}

/** {@inheritdoc} */
size_t run_first_weights_unit_tests(void) {
  size_t failures = check_starting_weights();
  failures += check_drawing_order();
  failures += check_drawn_weights();
  failures += check_starting_gates();
  failures += check_same_seed();
  failures += check_pair_order();
  failures += check_wrong_generators();
  return failures;
}
