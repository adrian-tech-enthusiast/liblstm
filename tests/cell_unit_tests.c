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
 * @file cell_unit_tests.c
 * @brief The tests of a cell: its two passes, and what it refuses. gradient_unit_tests.c compares
 *   its gradients with slopes.
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <num.h>
#include <test.h>
#include <test_arrays.h>
#include <test_numbers.h>
#include "../include/lstm_cell.h"
#include "cell_unit_tests.h"
#include "samples.h"

/**
 * The sizes of the cell in most of these tests.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 2
#define STEP_COUNT 3

/**
 * The numbers of the places that a pass writes: the states after each step, the last states, and
 * the gradients.
 */
#define PLACE_NUMBERS (STEP_COUNT * STATES_SIZE)

/**
 * A sequence for the cell.
 */
static double given_steps[STEP_COUNT * INPUT_SIZE] = {0.5, -1.0, 1.5, 0.25, -0.75, 2.0};

/**
 * A cell with a sequence, and places for everything that its two passes give.
 */
struct scene {

  /**
   * The cell.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The sequence: given_steps, with one more row and one more number, so that a test can give a
   * wrong size without reading behind the array.
   *
   * @var double steps[(STEP_COUNT + 1) * (INPUT_SIZE + 1)].
   */
  double steps[(STEP_COUNT + 1) * (INPUT_SIZE + 1)];

  /**
   * The sequence as a matrix.
   *
   * @var struct matrix input.
   */
  struct matrix input;

  /**
   * The numbers of the four vectors and of the two matrices below.
   *
   * @var double numbers[6][PLACE_NUMBERS + STATES_SIZE].
   */
  double numbers[6][PLACE_NUMBERS + STATES_SIZE];

  /**
   * The vectors of the two pairs of states.
   *
   * @var struct vector vectors[4].
   */
  struct vector vectors[4];

  /**
   * The states that go in.
   *
   * @var struct lstm_states in.
   */
  struct lstm_states in;

  /**
   * The states that come out.
   *
   * @var struct lstm_states out.
   */
  struct lstm_states out;

  /**
   * A row for each step with a number for each state.
   *
   * @var struct matrix by_states.
   */
  struct matrix by_states;

  /**
   * A row for each step with a number for each input.
   *
   * @var struct matrix by_input.
   */
  struct matrix by_input;
};

/**
 * Create a cell, its sequence and the places.
 *
 * @param struct scene *scene
 *   Receives them. free_scene() frees the cell.
 */
static void create_scene(struct scene *scene) {
  const struct lstm_cell_shape shape = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE};
  *scene = (struct scene){.cell = sample_create_cell(&shape, 41)};
  num_copy(given_steps, scene->steps, STEP_COUNT * INPUT_SIZE);
  for (size_t i = 0; i < 6; i++) {
    unit_test_mark_doubles(scene->numbers[i], PLACE_NUMBERS + STATES_SIZE);
  }
  for (size_t i = 0; i < 4; i++) {
    scene->vectors[i] = (struct vector){.items = scene->numbers[i], .count = STATES_SIZE};
  }
  num_fill(0.25, scene->numbers[0], STATES_SIZE);
  num_fill(-0.5, scene->numbers[1], STATES_SIZE);
  scene->in = (struct lstm_states){.hidden_state = &scene->vectors[0], .cell_state = &scene->vectors[1]};
  scene->out = (struct lstm_states){.hidden_state = &scene->vectors[2], .cell_state = &scene->vectors[3]};
  scene->input = (struct matrix){.items = scene->steps, .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
  scene->by_states = (struct matrix){.items = scene->numbers[4], .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  scene->by_input = (struct matrix){.items = scene->numbers[5], .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
}

/**
 * Free the cell of a scene.
 *
 * @param struct scene *scene
 *   The scene.
 */
static void free_scene(struct scene *scene) {
  lstm_cell_destroy(&scene->cell);
}

/**
 * Count the numbers that a pass has written into the places for its results.
 *
 * @param const struct scene *scene
 *   The scene.
 *
 * @return size_t
 *   How many aren't as create_scene() has left them.
 */
static size_t count_written(const struct scene *scene) {
  size_t written_count = 0;
  for (size_t i = 2; i < 6; i++) {
    written_count += unit_test_count_changed_doubles(scene->numbers[i], PLACE_NUMBERS + STATES_SIZE);
  }
  return written_count;
}

/**
 * Check what a pass gives: the last states and those of each step are what the cell shows.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_places(void) {
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass pass = {.input = &scene.input, .last_states = &scene.out, .hidden_states = &scene.by_states};
  enum lstm_status status = lstm_cell_forward(scene.cell, &pass);
  size_t failures = sample_check_status("the results of a sequence: the status", status, LSTM_OK);
  if (status != LSTM_OK) {
    free_scene(&scene);
    return failures;
  }
  for (size_t step = 0; step < STEP_COUNT; step++) {
    const double *row = matrix_view_row(&scene.by_states, step);
    const double *shown = lstm_cell_view_step(scene.cell, LSTM_STEP_HIDDEN_STATE, step);
    unit_test_begin_numbered_case("the hidden state after step", step);
    failures += unit_test_identical("is a row of the matrix", row, shown, STATES_SIZE);
    unit_test_end_case();
  }
  const double *cell_state = lstm_cell_view_step(scene.cell, LSTM_STEP_CELL_STATE, STEP_COUNT - 1);
  const double *hidden_state = lstm_cell_view_step(scene.cell, LSTM_STEP_HIDDEN_STATE, STEP_COUNT - 1);
  failures += unit_test_identical("the last hidden state", scene.vectors[2].items, hidden_state, STATES_SIZE);
  failures += unit_test_identical("the last cell state", scene.vectors[3].items, cell_state, STATES_SIZE);
  size_t written_count = count_written(&scene);
  failures += unit_test_size("the numbers that a sequence writes, and nothing behind them", written_count, PLACE_NUMBERS + (2 * STATES_SIZE));
  free_scene(&scene);
  return failures;
}

/**
 * Check every part of the first step by hand, with a memory and without one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_parts(void) {
  // One input and one state. The weights are 0, so each layer gives the activation of its bias.
  const struct lstm_cell_shape shape = {.input_size = 1, .states_size = 1};
  struct lstm_cell *cell = sample_create_cell(&shape, 1);
  struct parameter_block blocks[8];
  size_t block_count = lstm_cell_list_parameters(cell, blocks, 8);
  static const double biases[] = {1.0986122886681098, -1.0986122886681098, 0.54930614433405485, 0.0};
  for (size_t i = 0; i < block_count; i++) {
    blocks[i].values[0] = (i % 2 == 1) ? biases[i / 2] : 0.0;
    num_clear(blocks[i].values, (i % 2 == 1) ? 0 : blocks[i].count);
  }
  double number = 0.75;
  double memory[] = {0.25, 2.0};
  struct vector vectors[] = {{.items = &memory[0], .count = 1}, {.items = &memory[1], .count = 1}};
  const struct lstm_states first_states = {.hidden_state = &vectors[0], .cell_state = &vectors[1]};
  const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};

  // f = 3/4, i = 1/4, g = 1/2 and o = 1/2. So c = 3/4 * (the c before) + 1/8, and h = tanh(c) / 2.
  static const double expected[2][6] = {{0.75, 0.25, 0.5, 0.5, 0.125, 0.062176500885798104}, {0.75, 0.25, 0.5, 0.5, 1.625, 0.4626731126558705}};
  static const char *const names[] = {"a step without a memory", "a step with a memory"};
  size_t failures = unit_test_size("the blocks of a cell", block_count, 8);
  for (size_t i = 0; i < 2; i++) {
    const struct lstm_forward_pass pass = {.input = &input, .first_states = (i == 0) ? NULL : &first_states};
    enum lstm_status status = lstm_cell_forward(cell, &pass);
    double parts[6] = {0.0};
    for (size_t part = 0; part < 6 && status == LSTM_OK; part++) {
      parts[part] = lstm_cell_view_step(cell, (enum lstm_step_part)part, 0)[0];
    }
    struct unit_test_tolerance tolerance = unit_test_within(1e-15);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_OK);
    failures += unit_test_close_array("its six parts", tolerance, parts, expected[i], 6);
    unit_test_end_case();
  }
  lstm_cell_destroy(&cell);
  return failures;
}

/**
 * Check that a sequence starts from the states of a program, and that the next one without them
 * starts without a memory again.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_first_states(void) {
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass plain_pass = {.input = &scene.input, .hidden_states = &scene.by_states};
  const struct lstm_forward_pass memory_pass = {.input = &scene.input, .first_states = &scene.in, .hidden_states = &scene.by_states};
  double plain[PLACE_NUMBERS];
  double with_memory[PLACE_NUMBERS];
  enum lstm_status status = lstm_cell_forward(scene.cell, &plain_pass);
  num_copy(scene.by_states.items, plain, PLACE_NUMBERS);
  size_t failures = sample_check_status("a sequence without first states: the status", status, LSTM_OK);
  status = lstm_cell_forward(scene.cell, &memory_pass);
  num_copy(scene.by_states.items, with_memory, PLACE_NUMBERS);
  failures += sample_check_status("a sequence with first states: the status", status, LSTM_OK);
  failures += unit_test_report("a sequence with first states", "it starts from them", plain[0] != with_memory[0]);
  status = lstm_cell_forward(scene.cell, &plain_pass);
  failures += sample_check_status("the sequence after it: the status", status, LSTM_OK);
  failures += unit_test_identical("the sequence after it has no memory", scene.by_states.items, plain, PLACE_NUMBERS);

  // Each of the two states counts, and zeros are the same as none.
  static const char *const names[] = {"a first hidden state alone", "a first cell state alone"};
  for (size_t i = 0; i < 2; i++) {
    num_clear(scene.vectors[1 - i].items, STATES_SIZE);
    num_fill(0.5, scene.vectors[i].items, STATES_SIZE);
    status = lstm_cell_forward(scene.cell, &memory_pass);
    failures += unit_test_report(names[i], "it changes the first step", status == LSTM_OK && scene.by_states.items[0] != plain[0]);
  }
  num_clear(scene.vectors[1].items, STATES_SIZE);
  status = lstm_cell_forward(scene.cell, &memory_pass);
  failures += sample_check_status("first states of zeros: the status", status, LSTM_OK);
  failures += unit_test_identical("first states of zeros are no memory", scene.by_states.items, plain, PLACE_NUMBERS);
  free_scene(&scene);
  return failures;
}

/**
 * Check that a sequence gives the same states in pieces, when each piece starts from the last
 * states of the one before, and that the same object can take both.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_pieces(void) {
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass whole_pass = {.input = &scene.input, .hidden_states = &scene.by_states};
  enum lstm_status whole_status = lstm_cell_forward(scene.cell, &whole_pass);
  double whole[PLACE_NUMBERS];
  num_copy(scene.by_states.items, whole, PLACE_NUMBERS);

  // The first piece starts without a memory, and the two others from where the last one ended.
  size_t wrong_count = 0;
  for (size_t step = 0; step < STEP_COUNT; step++) {
    const struct matrix piece = {.items = &scene.steps[step * INPUT_SIZE], .row_count = 1, .column_count = INPUT_SIZE};
    const struct lstm_forward_pass pass = {.input = &piece, .first_states = (step == 0) ? NULL : &scene.out, .last_states = &scene.out};
    enum lstm_status status = lstm_cell_forward(scene.cell, &pass);
    bool is_same = (status == LSTM_OK && unit_test_are_same_numbers(scene.vectors[2].items, &whole[step * STATES_SIZE], STATES_SIZE));
    wrong_count += is_same ? 0 : 1;
  }
  free_scene(&scene);
  size_t failures = sample_check_status("a sequence in one piece: the status", whole_status, LSTM_OK);
  return failures + unit_test_size("a sequence in three pieces: the steps that have other states", wrong_count, 0);
}

/**
 * Check that the matrix for the hidden states can be the input itself, because a sequence is read
 * before anything is written.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_shared_matrix(void) {
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass pass = {.input = &scene.input, .hidden_states = &scene.by_states};
  enum lstm_status status = lstm_cell_forward(scene.cell, &pass);
  size_t failures = sample_check_status("a matrix of its own: the status", status, LSTM_OK);
  const struct lstm_forward_pass shared_pass = {.input = &scene.input, .hidden_states = &scene.input};
  status = lstm_cell_forward(scene.cell, &shared_pass);
  failures += sample_check_status("one matrix for the input and the hidden states: the status", status, LSTM_OK);
  failures += unit_test_identical("one matrix for the input and the hidden states", scene.input.items, scene.by_states.items, PLACE_NUMBERS);
  free_scene(&scene);
  return failures;
}

/**
 * A forward pass that is refused.
 */
struct wrong_forward {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the cell says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The pass.
   *
   * @var struct lstm_forward_pass pass.
   */
  struct lstm_forward_pass pass;
};

/**
 * Run a sequence that is refused after one that isn't, and look at what stays.
 *
 * @param struct scene *scene
 *   The scene, in which no pass has written anything yet.
 * @param const char *group
 *   The first part of the name of the case.
 * @param const char *name
 *   The second part. Together they say what is wrong.
 * @param const struct lstm_forward_pass *pass
 *   The pass.
 * @param enum lstm_status expected_status
 *   What the cell has to say.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t refuse_forward(struct scene *scene, const char *group, const char *name, const struct lstm_forward_pass *pass, enum lstm_status expected_status) {
  const struct lstm_forward_pass right_pass = {.input = &scene->input};
  enum lstm_status right_status = lstm_cell_forward(scene->cell, &right_pass);
  enum lstm_status status = lstm_cell_forward(scene->cell, pass);
  double ones[PLACE_NUMBERS];
  num_fill(1.0, ones, PLACE_NUMBERS);
  const struct matrix d_hidden_states = {.items = ones, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  const struct lstm_backward_pass backward_pass = {.d_hidden_states = &d_hidden_states, .d_input = &scene->by_input};
  enum lstm_status backward_status = lstm_cell_backward(scene->cell, &backward_pass);
  const struct lstm_backward_pass last_pass = {.d_last_states = &scene->in};
  enum lstm_status last_status = lstm_cell_backward(scene->cell, &last_pass);
  const double *step = lstm_cell_view_step(scene->cell, LSTM_STEP_HIDDEN_STATE, 0);
  sample_begin_case(group, name);
  size_t failures = sample_check_status("the sequence before it", right_status, LSTM_OK);
  failures += sample_check_status("its status", status, expected_status);
  failures += sample_check_status("the status of a backward pass after it", backward_status, LSTM_BAD_ARGUMENT);
  failures += sample_check_status("the status of one from the last states", last_status, LSTM_BAD_ARGUMENT);
  failures += unit_test_null("the first step after it", step);
  size_t written_count = count_written(scene);
  failures += unit_test_size("the numbers that the two have written", written_count, 0);
  unit_test_end_case();
  return failures;
}

/**
 * Check what a forward pass refuses.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_forward_passes(void) {
  struct scene scene;
  create_scene(&scene);
  double wrong[STEP_COUNT * INPUT_SIZE] = {0.0};
  double endless[STEP_COUNT * INPUT_SIZE] = {0.0};
  wrong[(STEP_COUNT * INPUT_SIZE) - 1] = (double)NAN;
  endless[0] = (double)INFINITY;
  const struct matrix no_array = {.items = NULL, .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
  const struct matrix no_rows = {.items = scene.steps, .row_count = 0, .column_count = INPUT_SIZE};
  const struct matrix narrow = {.items = scene.steps, .row_count = STEP_COUNT, .column_count = INPUT_SIZE - 1};
  const struct matrix wide = {.items = scene.steps, .row_count = STEP_COUNT, .column_count = INPUT_SIZE + 1};
  const struct matrix with_nan = {.items = wrong, .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
  const struct matrix with_infinity = {.items = endless, .row_count = STEP_COUNT, .column_count = INPUT_SIZE};
  struct matrix few_rows = {.items = scene.numbers[4], .row_count = STEP_COUNT - 1, .column_count = STATES_SIZE};
  struct matrix many_rows = {.items = scene.numbers[4], .row_count = STEP_COUNT + 1, .column_count = STATES_SIZE};
  struct matrix few_columns = {.items = scene.numbers[4], .row_count = STEP_COUNT, .column_count = STATES_SIZE - 1};
  struct matrix many_columns = {.items = scene.steps, .row_count = STEP_COUNT, .column_count = STATES_SIZE + 1};
  struct matrix no_place = {.items = NULL, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  const struct wrong_forward tests[] = {
    {"a sequence without an input", LSTM_BAD_ARGUMENT, {.input = NULL}},
    {"a place, and no input", LSTM_BAD_ARGUMENT, {.input = NULL, .hidden_states = &scene.by_states}},
    {"an input without its array", LSTM_BAD_ARGUMENT, {.input = &no_array}},
    {"an input without a step", LSTM_BAD_ARGUMENT, {.input = &no_rows}},
    {"an input with too few columns", LSTM_BAD_ARGUMENT, {.input = &narrow}},
    {"an input with too many columns", LSTM_BAD_ARGUMENT, {.input = &wide}},
    {"an input whose last number is NaN", LSTM_NOT_FINITE, {.input = &with_nan}},
    {"an input whose first number is infinite", LSTM_NOT_FINITE, {.input = &with_infinity}},
    {"a place with too few rows", LSTM_BAD_ARGUMENT, {.input = &scene.input, .hidden_states = &few_rows}},
    {"a place with too many rows", LSTM_BAD_ARGUMENT, {.input = &scene.input, .hidden_states = &many_rows}},
    {"a place with too few columns", LSTM_BAD_ARGUMENT, {.input = &scene.input, .hidden_states = &few_columns}},
    {"a place with too many columns", LSTM_BAD_ARGUMENT, {.input = &scene.input, .hidden_states = &many_columns}},
    {"a place without its array", LSTM_BAD_ARGUMENT, {.input = &scene.input, .hidden_states = &no_place}},
  };
  size_t failures = refuse_forward(&scene, "a forward pass", "nothing at all", NULL, LSTM_BAD_ARGUMENT);
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failures += refuse_forward(&scene, "a forward pass", tests[i].name, &tests[i].pass, tests[i].status);
  }
  const struct lstm_forward_pass right_pass = {.input = &scene.input};
  enum lstm_status status = lstm_cell_forward(NULL, &right_pass);
  failures += sample_check_status("a sequence without a cell: the status", status, LSTM_BAD_ARGUMENT);
  free_scene(&scene);
  return failures;
}

/**
 * Two states that don't fit a cell, or that aren't finite.
 */
struct wrong_states {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The states.
   *
   * @var struct lstm_states states.
   */
  struct lstm_states states;
};

/**
 * Check what the two passes say to states that don't fit the cell, at each of their places.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_states(void) {
  struct scene scene;
  create_scene(&scene);
  struct vector right = {.items = scene.numbers[0], .count = STATES_SIZE};
  struct vector too_short = {.items = scene.numbers[0], .count = STATES_SIZE - 1};
  struct vector too_long = {.items = scene.numbers[0], .count = STATES_SIZE + 1};
  struct vector no_array = {.items = NULL, .count = STATES_SIZE};
  struct wrong_states tests[] = {
    {"a missing hidden state", {NULL, &right}},
    {"a missing cell state", {&right, NULL}},
    {"a hidden state without its array", {&no_array, &right}},
    {"a cell state without its array", {&right, &no_array}},
    {"a hidden state that is too short", {&too_short, &right}},
    {"a cell state that is too short", {&right, &too_short}},
    {"a hidden state that is too long", {&too_long, &right}},
    {"a cell state that is too long", {&right, &too_long}},
  };
  double ones[PLACE_NUMBERS];
  num_fill(1.0, ones, PLACE_NUMBERS);
  const struct matrix d_hidden_states = {.items = ones, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    const struct lstm_forward_pass first_pass = {.input = &scene.input, .first_states = &tests[i].states, .last_states = &scene.out};
    const struct lstm_forward_pass last_pass = {.input = &scene.input, .last_states = &tests[i].states, .hidden_states = &scene.by_states};
    failures += refuse_forward(&scene, tests[i].name, "as a first state", &first_pass, LSTM_BAD_ARGUMENT);
    failures += refuse_forward(&scene, tests[i].name, "as a last state", &last_pass, LSTM_BAD_ARGUMENT);
    const struct lstm_forward_pass right_pass = {.input = &scene.input};
    const struct lstm_backward_pass d_last_pass = {.d_hidden_states = &d_hidden_states, .d_last_states = &tests[i].states, .d_input = &scene.by_input};
    const struct lstm_backward_pass d_first_pass = {.d_hidden_states = &d_hidden_states, .d_first_states = &tests[i].states, .d_input = &scene.by_input};
    enum lstm_status forward_status = lstm_cell_forward(scene.cell, &right_pass);
    enum lstm_status d_last_status = lstm_cell_backward(scene.cell, &d_last_pass);
    enum lstm_status d_first_status = lstm_cell_backward(scene.cell, &d_first_pass);
    unit_test_begin_case(tests[i].name);
    failures += sample_check_status("before the gradients: the status", forward_status, LSTM_OK);
    failures += sample_check_status("as a gradient that goes in: the status", d_last_status, LSTM_BAD_ARGUMENT);
    failures += sample_check_status("as a gradient that comes out: the status", d_first_status, LSTM_BAD_ARGUMENT);
    size_t written_count = count_written(&scene);
    failures += unit_test_size("the numbers that the gradients have written", written_count, 0);
    unit_test_end_case();
  }
  free_scene(&scene);
  return failures;
}

/**
 * Check what a cell says to states and gradients that aren't finite, and that it works again
 * afterwards.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_states(void) {
  static const char *const names[] = {"an infinite hidden state", "a hidden state that isn't a number", "an infinite cell state", "a cell state that isn't a number"};
  static const double wrong_numbers[] = {INFINITY, NAN, -INFINITY, NAN};
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass memory_pass = {.input = &scene.input, .first_states = &scene.in};
  const struct lstm_backward_pass backward_pass = {.d_last_states = &scene.in, .d_first_states = &scene.out};
  const struct lstm_backward_pass right_pass = {.d_last_states = &scene.in};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    double *place = &scene.vectors[i / 2].items[STATES_SIZE - 1];
    double kept = *place;
    *place = wrong_numbers[i];
    failures += refuse_forward(&scene, names[i], "before the first step", &memory_pass, LSTM_NOT_FINITE);
    *place = kept;
    enum lstm_status forward_status = lstm_cell_forward(scene.cell, &memory_pass);
    *place = wrong_numbers[i];
    enum lstm_status status = lstm_cell_backward(scene.cell, &backward_pass);
    *place = kept;
    enum lstm_status right_status = lstm_cell_backward(scene.cell, &right_pass);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the next sequence: the status", forward_status, LSTM_OK);
    failures += sample_check_status("as a gradient: the status", status, LSTM_NOT_FINITE);
    size_t written_count = count_written(&scene);
    failures += unit_test_size("as a gradient: the numbers that are written", written_count, 0);
    failures += sample_check_status("a right gradient after it: the status", right_status, LSTM_OK);
    unit_test_end_case();
  }
  free_scene(&scene);
  return failures;
}

/**
 * A backward pass that is refused.
 */
struct wrong_backward {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the cell says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The pass.
   *
   * @var struct lstm_backward_pass pass.
   */
  struct lstm_backward_pass pass;
};

/**
 * Check what a backward pass refuses, and that the sequence can go back after each refusal.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_backward_passes(void) {
  struct scene scene;
  create_scene(&scene);
  double numbers[(STEP_COUNT + 1) * (STATES_SIZE + 1)] = {0.0};
  double wrong[PLACE_NUMBERS] = {0.0};
  wrong[PLACE_NUMBERS - 1] = (double)NAN;
  const struct matrix right = {.items = numbers, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  const struct matrix with_nan = {.items = wrong, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  struct matrix no_array = {.items = NULL, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  struct matrix few_rows = {.items = scene.numbers[4], .row_count = STEP_COUNT - 1, .column_count = STATES_SIZE};
  struct matrix many_rows = {.items = scene.numbers[4], .row_count = STEP_COUNT + 1, .column_count = STATES_SIZE};
  struct matrix few_columns = {.items = scene.numbers[4], .row_count = STEP_COUNT, .column_count = STATES_SIZE - 1};
  struct matrix many_columns = {.items = numbers, .row_count = STEP_COUNT, .column_count = STATES_SIZE + 1};
  const struct wrong_backward tests[] = {
    {"a pass without a gradient", LSTM_BAD_ARGUMENT, {.d_input = &scene.by_input}},
    {"a gradient without its array", LSTM_BAD_ARGUMENT, {.d_hidden_states = &no_array}},
    {"a gradient with too few rows", LSTM_BAD_ARGUMENT, {.d_hidden_states = &few_rows}},
    {"a gradient with too many rows", LSTM_BAD_ARGUMENT, {.d_hidden_states = &many_rows}},
    {"a gradient with too few columns", LSTM_BAD_ARGUMENT, {.d_hidden_states = &few_columns}},
    {"a gradient with too many columns", LSTM_BAD_ARGUMENT, {.d_hidden_states = &many_columns}},
    {"a gradient whose last number is NaN", LSTM_NOT_FINITE, {.d_hidden_states = &with_nan, .d_input = &scene.by_input}},
    {"a place without its array", LSTM_BAD_ARGUMENT, {.d_hidden_states = &right, .d_input = &no_array}},
    {"a place with too few rows", LSTM_BAD_ARGUMENT, {.d_hidden_states = &right, .d_input = &few_rows}},
    {"a place with too many rows", LSTM_BAD_ARGUMENT, {.d_hidden_states = &right, .d_input = &many_rows}},
    {"a place with too few columns", LSTM_BAD_ARGUMENT, {.d_hidden_states = &right, .d_input = &few_columns}},
    {"a place with too many columns", LSTM_BAD_ARGUMENT, {.d_hidden_states = &right, .d_input = &many_columns}},
  };
  const struct lstm_forward_pass forward_pass = {.input = &scene.input};
  const struct lstm_backward_pass right_pass = {.d_hidden_states = &right};
  enum lstm_status status = lstm_cell_backward(scene.cell, &right_pass);
  size_t failures = sample_check_status("a cell without a sequence: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_cell_backward(NULL, &right_pass);
  failures += sample_check_status("a backward pass without a cell: the status", status, LSTM_BAD_ARGUMENT);
  for (size_t i = 0; i <= sizeof(tests) / sizeof(tests[0]); i++) {
    bool has_pass = (i < sizeof(tests) / sizeof(tests[0]));
    enum lstm_status forward_status = lstm_cell_forward(scene.cell, &forward_pass);
    status = lstm_cell_backward(scene.cell, has_pass ? &tests[i].pass : NULL);
    enum lstm_status right_status = lstm_cell_backward(scene.cell, &right_pass);
    sample_begin_case("a backward pass", has_pass ? tests[i].name : "nothing at all");
    failures += sample_check_status("the sequence before it", forward_status, LSTM_OK);
    failures += sample_check_status("its status", status, has_pass ? tests[i].status : LSTM_BAD_ARGUMENT);
    size_t written_count = count_written(&scene);
    failures += unit_test_size("the numbers that it has written", written_count, 0);
    failures += sample_check_status("a right one after it", right_status, LSTM_OK);
    unit_test_end_case();
  }
  free_scene(&scene);
  return failures;
}

/**
 * Check that a sequence goes back once, and that running it again gives the same gradient, also
 * when a longer and a shorter one were in between.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_going_back_once(void) {
  struct scene scene;
  create_scene(&scene);
  double ones[PLACE_NUMBERS];
  num_fill(1.0, ones, PLACE_NUMBERS);
  double many_steps[9 * INPUT_SIZE];
  num_fill(0.5, many_steps, 9 * INPUT_SIZE);
  const struct matrix d_hidden_states = {.items = ones, .row_count = STEP_COUNT, .column_count = STATES_SIZE};
  const struct lstm_backward_pass backward_pass = {.d_hidden_states = &d_hidden_states};
  const struct lstm_forward_pass forward_pass = {.input = &scene.input};
  struct parameter_block blocks[8];
  size_t block_count = lstm_cell_list_parameters(scene.cell, blocks, 8);
  enum lstm_status first_status = lstm_cell_forward(scene.cell, &forward_pass);
  enum lstm_status status = lstm_cell_backward(scene.cell, &backward_pass);
  double first[8];
  for (size_t i = 0; i < block_count; i++) {
    first[i] = blocks[i].gradient[0];
  }
  size_t failures = unit_test_report("a sequence", "it goes back", first_status == LSTM_OK && status == LSTM_OK);
  status = lstm_cell_backward(scene.cell, &backward_pass);
  failures += sample_check_status("the same sequence once more: the status", status, LSTM_BAD_ARGUMENT);
  static const size_t step_counts[] = {9, 1};
  for (size_t i = 0; i < 2; i++) {
    const struct matrix other = {.items = many_steps, .row_count = step_counts[i], .column_count = INPUT_SIZE};
    const struct lstm_forward_pass other_pass = {.input = &other};
    status = lstm_cell_forward(scene.cell, &other_pass);
    const double *behind = lstm_cell_view_step(scene.cell, LSTM_STEP_HIDDEN_STATE, step_counts[i]);
    const double *last = lstm_cell_view_step(scene.cell, LSTM_STEP_HIDDEN_STATE, step_counts[i] - 1);
    unit_test_begin_numbered_case("a sequence in between, number", i);
    failures += unit_test_report("its steps", "the last one is there", status == LSTM_OK && last != NULL);
    failures += unit_test_null("the step behind its last one", behind);
    unit_test_end_case();
  }
  first_status = lstm_cell_forward(scene.cell, &forward_pass);
  status = lstm_cell_backward(scene.cell, &backward_pass);
  double again[8];
  for (size_t i = 0; i < block_count; i++) {
    again[i] = blocks[i].gradient[0];
  }
  failures += unit_test_report("the sequence after a new forward pass", "it goes back", first_status == LSTM_OK && status == LSTM_OK);
  failures += unit_test_report("the gradient of a sequence", "it isn't 0", block_count == 8 && first[0] != 0.0);
  failures += unit_test_identical("the gradient of the same sequence again", again, first, block_count);
  free_scene(&scene);
  return failures;
}

/**
 * A backward pass in which exactly one number becomes infinite.
 */
struct infinite_gradient {

  /**
   * Which number it is.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The input of both steps, which has one number.
   *
   * @var double input.
   */
  double input;

  /**
   * The weight of the candidate for the input, and the one for the state.
   *
   * @var double weights[2].
   */
  double weights[2];

  /**
   * The gradient by the hidden state after each of the two steps.
   *
   * @var double d_hidden_state.
   */
  double d_hidden_state;

  /**
   * True when only a program that asks for the gradients by the input and by the first states
   * sees the number.
   *
   * @var bool is_asked_for.
   */
  bool is_asked_for;
};

/**
 * Check that a gradient that isn't finite is refused, wherever it stands.
 *
 * The input gate and the output gate are open, and the forget gate is shut. The candidate is 0. So
 * the gradient by the sum of the candidate is that by the hidden state, at each step.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_gradients(void) {
  static const struct infinite_gradient tests[] = {
    {"the bias of the candidate: 2 * 1e308", 0.0, {0.0, 0.0}, 1e308, false},
    {"the weight of the candidate: 2 * 2 * 6e307", 2.0, {0.0, 0.0}, 6e307, false},
    {"the gradient by the input: 1e300 * 1e10", 0.0, {1e300, 0.0}, 1e10, true},
    {"the gradient by the first hidden state: 1e300 * 1e300 * 1e5", 0.0, {0.0, 1e300}, 1e5, true},
  };
  const struct lstm_cell_shape shape = {.input_size = 1, .states_size = 1};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    struct lstm_cell *cell = sample_create_cell(&shape, 47);
    struct parameter_block blocks[8];
    size_t block_count = lstm_cell_list_parameters(cell, blocks, 8);
    for (size_t j = 0; j < block_count; j++) {
      num_clear(blocks[j].values, blocks[j].count);
    }
    num_copy(tests[i].weights, blocks[4].values, 2);
    blocks[1].values[0] = -800.0;
    blocks[3].values[0] = 40.0;
    blocks[7].values[0] = 40.0;
    double steps[] = {tests[i].input, tests[i].input};
    double d_steps[] = {tests[i].d_hidden_state, tests[i].d_hidden_state};
    double marks[4];
    unit_test_mark_doubles(marks, 4);
    const struct matrix input = {.items = steps, .row_count = 2, .column_count = 1};
    const struct matrix d_hidden_states = {.items = d_steps, .row_count = 2, .column_count = 1};
    struct matrix d_input = {.items = marks, .row_count = 2, .column_count = 1};
    struct vector vectors[] = {{.items = &marks[2], .count = 1}, {.items = &marks[3], .count = 1}};
    struct lstm_states d_first_states = {.hidden_state = &vectors[0], .cell_state = &vectors[1]};
    const struct lstm_forward_pass forward_pass = {.input = &input};
    const struct lstm_backward_pass asking_pass = {.d_hidden_states = &d_hidden_states, .d_first_states = &d_first_states, .d_input = &d_input};
    const struct lstm_backward_pass plain_pass = {.d_hidden_states = &d_hidden_states};
    enum lstm_status forward_status = lstm_cell_forward(cell, &forward_pass);
    enum lstm_status asking_status = lstm_cell_backward(cell, &asking_pass);
    forward_status = (forward_status == LSTM_OK) ? lstm_cell_forward(cell, &forward_pass) : forward_status;
    enum lstm_status plain_status = lstm_cell_backward(cell, &plain_pass);
    unit_test_begin_case(tests[i].name);
    failures += sample_check_status("the sequence", forward_status, LSTM_OK);
    failures += sample_check_status("a pass that asks for everything", asking_status, LSTM_RESULT_NOT_FINITE);
    size_t written_count = unit_test_count_changed_doubles(marks, 4);
    failures += unit_test_size("the numbers that it has written", written_count, 0);
    failures += sample_check_status("a pass that asks for the parameters only", plain_status, tests[i].is_asked_for ? LSTM_OK : LSTM_RESULT_NOT_FINITE);
    unit_test_end_case();
    lstm_cell_destroy(&cell);
  }
  return failures;
}

/**
 * Check a gradient of which only the part of the forget gate isn't finite.
 *
 * All parameters are 0, so the forget gate is open by half. Its gradient is that by the last cell
 * state, times the first cell state, times 1/4: 1e10 * 1e300 / 4. The candidate is 0, and so is the
 * gradient of the input gate.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_forget_gate(void) {
  const struct lstm_cell_shape shape = {.input_size = 1, .states_size = 1};
  struct lstm_cell *cell = sample_create_cell(&shape, 47);
  struct parameter_block blocks[8];
  size_t block_count = lstm_cell_list_parameters(cell, blocks, 8);
  for (size_t i = 0; i < block_count; i++) {
    num_clear(blocks[i].values, blocks[i].count);
  }
  double number = 0.5;
  double first_numbers[] = {0.0, 1e300};
  double d_last_numbers[] = {0.0, 1e10};
  const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
  struct vector first[] = {{.items = &first_numbers[0], .count = 1}, {.items = &first_numbers[1], .count = 1}};
  struct vector d_last[] = {{.items = &d_last_numbers[0], .count = 1}, {.items = &d_last_numbers[1], .count = 1}};
  const struct lstm_states first_states = {.hidden_state = &first[0], .cell_state = &first[1]};
  const struct lstm_states d_last_states = {.hidden_state = &d_last[0], .cell_state = &d_last[1]};
  const struct lstm_forward_pass forward_pass = {.input = &input, .first_states = &first_states};
  const struct lstm_backward_pass backward_pass = {.d_last_states = &d_last_states};
  enum lstm_status forward_status = lstm_cell_forward(cell, &forward_pass);
  enum lstm_status status = lstm_cell_backward(cell, &backward_pass);
  size_t failures = sample_check_status("a forget gate with an infinite gradient: the sequence", forward_status, LSTM_OK);
  failures += sample_check_status("a forget gate with an infinite gradient: the status", status, LSTM_RESULT_NOT_FINITE);
  for (size_t i = 2; i < block_count; i++) {
    bool is_finite = num_are_finite(blocks[i].gradient, blocks[i].count);
    unit_test_begin_numbered_case("the gradient beside that of the forget gate, block", i);
    failures += unit_test_report("its numbers", "they are finite", is_finite);
    unit_test_end_case();
  }
  lstm_cell_destroy(&cell);
  return failures;
}

/**
 * Check a gradient of which only the last weights aren't finite: those of the output gate.
 *
 * All parameters are 0, so each gate is open by half, and the cell state is 60 / 2. Its tanh() is 1
 * and can't change, so nothing goes back to the other three layers. The gradient of the output gate
 * is 1e10 / 4, and that of its first weight is this times the input.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_last_weight(void) {
  static const double inputs[] = {1.0, 1e300};
  static const enum lstm_status expected[] = {LSTM_OK, LSTM_RESULT_NOT_FINITE};
  static const char *const names[] = {"the gradient of the output gate: 2.5e9 * 1", "the gradient of the output gate: 2.5e9 * 1e300"};
  const struct lstm_cell_shape shape = {.input_size = 1, .states_size = 1};
  struct lstm_cell *cell = sample_create_cell(&shape, 47);
  struct parameter_block blocks[8];
  size_t block_count = lstm_cell_list_parameters(cell, blocks, 8);
  for (size_t i = 0; i < block_count; i++) {
    num_clear(blocks[i].values, blocks[i].count);
  }
  double first_numbers[] = {0.0, 60.0};
  struct vector first[] = {{.items = &first_numbers[0], .count = 1}, {.items = &first_numbers[1], .count = 1}};
  const struct lstm_states first_states = {.hidden_state = &first[0], .cell_state = &first[1]};
  double d_number = 1e10;
  const struct matrix d_hidden_states = {.items = &d_number, .row_count = 1, .column_count = 1};
  const struct lstm_backward_pass backward_pass = {.d_hidden_states = &d_hidden_states};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    double number = inputs[i];
    const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
    const struct lstm_forward_pass forward_pass = {.input = &input, .first_states = &first_states};
    enum lstm_status forward_status = lstm_cell_forward(cell, &forward_pass);
    enum lstm_status backward_status = lstm_cell_backward(cell, &backward_pass);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the sequence", forward_status, LSTM_OK);
    failures += sample_check_status("the way back", backward_status, expected[i]);
    failures += unit_test_value("the bias", blocks[7].gradient[0], 2.5e9);
    unit_test_end_case();
  }
  lstm_cell_destroy(&cell);
  return failures;
}

/**
 * Check what a cell says when its states aren't finite: two weights that are infinite beside the
 * inputs, one with each sign, have no sum.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_results(void) {
  static const char *const names[] = {"weights of the candidate that are too large", "weights of the output gate that are too large"};
  static const size_t places[] = {4, 6};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    struct scene scene;
    create_scene(&scene);
    scene.steps[2 * INPUT_SIZE] = 100.0;
    scene.steps[(2 * INPUT_SIZE) + 1] = -100.0;
    struct parameter_block blocks[8];
    size_t block_count = lstm_cell_list_parameters(scene.cell, blocks, 8);
    const struct lstm_forward_pass pass = {.input = &scene.input, .last_states = &scene.out, .hidden_states = &scene.by_states};
    num_fill(1e307, blocks[places[i]].values, (block_count == 8) ? INPUT_SIZE : 0);
    enum lstm_status status = lstm_cell_forward(scene.cell, &pass);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_RESULT_NOT_FINITE);
    size_t written_count = count_written(&scene);
    failures += unit_test_size("the numbers that are written", written_count, 0);
    const double *step = lstm_cell_view_step(scene.cell, LSTM_STEP_CELL_STATE, 0);
    failures += unit_test_null("the first step", step);
    unit_test_end_case();
    free_scene(&scene);
  }
  return failures;
}

/**
 * Check what a new cell refuses, and the calls without one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_cells(void) {
  const struct lstm_cell_shape no_input = {.input_size = 0, .states_size = 1};
  const struct lstm_cell_shape no_states = {.input_size = 1, .states_size = 0};
  const struct lstm_cell_shape right_shape = {.input_size = 3, .states_size = 4};
  const struct lstm_cell_shape huge_sum = {.input_size = SIZE_MAX, .states_size = 1};
  const struct lstm_cell_shape huge_product = {.input_size = 1, .states_size = SIZE_MAX / 64};
  static const char *const names[] = {"no shape", "no input", "no states", "sizes whose sum is too large", "sizes whose product is too large"};
  const struct lstm_cell_shape *const shapes[] = {NULL, &no_input, &no_states, &huge_sum, &huge_product};
  static const enum lstm_status statuses[] = {LSTM_BAD_ARGUMENT, LSTM_BAD_ARGUMENT, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, LSTM_TOO_LARGE};
  double number = 0.5;
  struct unit_test_planned_numbers numbers = {.numbers = &number, .count = 1, .given_count = 0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
    struct lstm_cell *cell = sample_create_cell(&right_shape, 1);
    struct lstm_cell *kept = cell;
    enum lstm_status status = lstm_cell_create(shapes[i], unit_test_next_number, &numbers, &cell);
    lstm_cell_destroy(&kept);
    sample_begin_case("a new cell", names[i]);
    failures += sample_check_status("the status", status, statuses[i]);
    failures += unit_test_null("the cell", cell);
    unit_test_end_case();
  }
  failures += unit_test_size("the refused cells draw no number", numbers.given_count, 0);
  struct lstm_cell *cell = NULL;
  enum lstm_status status = lstm_cell_create(&right_shape, NULL, NULL, &cell);
  failures += sample_check_status("a cell without a generator: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_cell_create(&right_shape, unit_test_next_number, &numbers, NULL);
  failures += sample_check_status("a cell without a place: the status", status, LSTM_BAD_ARGUMENT);

  // What a cell says about itself, and the calls without one.
  cell = sample_create_cell(&right_shape, 1);
  struct lstm_cell_shape shape = lstm_cell_shape(cell);
  failures += unit_test_report("the shape of a cell", "it is the one of its creation", shape.input_size == 3 && shape.states_size == 4);
  shape = lstm_cell_shape(NULL);
  failures += unit_test_report("the shape of no cell", "both sizes are 0", shape.input_size == 0 && shape.states_size == 0);
  struct parameter_block blocks[8];
  size_t listed_count = lstm_cell_list_parameters(cell, NULL, 0);
  failures += unit_test_size("the blocks of a cell: their number", listed_count, 8);
  listed_count = lstm_cell_list_parameters(cell, blocks, 7);
  failures += unit_test_size("the blocks of a cell: no room for the last one", listed_count, 0);
  listed_count = lstm_cell_list_parameters(NULL, blocks, 8);
  failures += unit_test_size("the blocks of no cell", listed_count, 0);
  const double *step = lstm_cell_view_step(cell, LSTM_STEP_CELL_STATE, 0);
  failures += unit_test_null("a step of a cell without a sequence", step);
  step = lstm_cell_view_step(NULL, LSTM_STEP_CELL_STATE, 0);
  failures += unit_test_null("a step of no cell", step);
  lstm_cell_destroy(&cell);
  failures += unit_test_null("a cell that is destroyed", cell);
  lstm_cell_destroy(&cell);
  lstm_cell_destroy(NULL);
  return failures;
}

/**
 * Check what the view of a step says to a part that doesn't exist.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_unknown_parts(void) {
  struct scene scene;
  create_scene(&scene);
  const struct lstm_forward_pass pass = {.input = &scene.input};
  enum lstm_status status = lstm_cell_forward(scene.cell, &pass);
  size_t failures = sample_check_status("a sequence to look at: the status", status, LSTM_OK);
  const double *step = lstm_cell_view_step(scene.cell, (enum lstm_step_part)6, 0);
  failures += unit_test_null("the part behind the last one", step);
  step = lstm_cell_view_step(scene.cell, (enum lstm_step_part)-1, 0);
  failures += unit_test_null("the part before the first one", step);
  step = lstm_cell_view_step(scene.cell, LSTM_STEP_HIDDEN_STATE, STEP_COUNT);
  failures += unit_test_null("the step behind the last one", step);
  free_scene(&scene);
  return failures;
}

/** {@inheritdoc} */
size_t run_cell_unit_tests(void) {
  size_t failures = check_parts();
  failures += check_places();
  failures += check_first_states();
  failures += check_pieces();
  failures += check_shared_matrix();
  failures += check_going_back_once();
  failures += check_refused_cells();
  failures += check_unknown_parts();
  failures += check_wrong_forward_passes();
  failures += check_wrong_states();
  failures += check_infinite_states();
  failures += check_wrong_backward_passes();
  failures += check_infinite_gradients();
  failures += check_infinite_forget_gate();
  failures += check_infinite_last_weight();
  failures += check_infinite_results();
  return failures;
}
