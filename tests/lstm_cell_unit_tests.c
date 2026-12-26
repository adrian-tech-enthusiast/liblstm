#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <allocator.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_cell_internal.h"
#include "../src/lstm_cell_trainable_params.h"
#include "lstm_cell_unit_tests.h"
#include "test_log.h"
#include "test_memory.h"
#include "test_sequence.h"

/**
 * How far a result may be from the one worked out by hand. All of them are near 1.
 */
#define TOLERANCE 1e-15

/**
 * A generator that gives 0, 1/4, 1/2 and 3/4, and then begins again.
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
 * With 1 input and 2 states, a gate has 2 rows and 3 columns, so r = sqrt(6 / 5). The output has 1 row and
 * 2 columns, so r = sqrt(6 / 3). The generator's 0, 1/4, 1/2 and 3/4 become -r, -r/2, 0 and r/2.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_starting_weights(void) {
  int given_count = 0;
  struct lstm_cell *cell = lstm_cell_create(1, 1, 1, 2, 0.1, give_quarters, &given_count);
  if (cell == NULL) {
    return unit_test_report("the starting weights", 0, "the cell can be created");
  }
  const double gate = 1.0954451150103322;
  const double output = 1.4142135623730951;
  const double expected_f[] = {-gate, -gate / 2.0, 0.0, gate / 2.0, -gate, -gate / 2.0};
  const double expected_i[] = {0.0, gate / 2.0, -gate, -gate / 2.0, 0.0, gate / 2.0};
  const double expected_y[] = {-output, -output / 2.0};
  const double ones[] = {1.0, 1.0};
  const double zeros[] = {0.0, 0.0};
  const struct lstm_cell_trainable_params *params = cell->params;
  int failures = 0;
  failures += unit_test_array("the forget gate's weights", params->w_f->items, expected_f, 6, TOLERANCE);
  failures += unit_test_array("the input gate's weights", params->w_i->items, expected_i, 6, TOLERANCE);
  failures += unit_test_array("the candidate's weights", params->w_c->items, expected_f, 6, TOLERANCE);
  failures += unit_test_array("the output gate's weights", params->w_o->items, expected_i, 6, TOLERANCE);
  failures += unit_test_array("the output's weights", params->w_y->items, expected_y, 2, TOLERANCE);
  failures += unit_test_identical("the forget gate's bias is 1", params->b_f->items, ones, 2);
  failures += unit_test_identical("the input gate's bias is 0", params->b_i->items, zeros, 2);
  failures += unit_test_identical("the candidate's bias is 0", params->b_c->items, zeros, 2);
  failures += unit_test_identical("the output gate's bias is 0", params->b_o->items, zeros, 2);
  failures += unit_test_identical("the output's bias is 0", params->b_y->items, zeros, 1);
  lstm_cell_destroy(cell);
  return failures;
}

/**
 * Check 1,000 drawn weights: all lie between -r and r, and their mean is within five standard errors of 0.
 * The standard deviation of a number that is drawn evenly between -r and r is r / sqrt(3).
 *
 * @return int
 *   The number of failed checks.
 */
static int check_drawn_weights(void) {
  struct prng *prng = prng_create(20);
  struct lstm_cell *cell = lstm_cell_create(1, 30, 1, 20, 0.1, test_uniform, prng);
  prng_destroy(prng);
  if (cell == NULL) {
    return unit_test_report("1,000 drawn weights", 0, "the cell can be created");
  }

  // 20 states with 30 inputs and 20 states before the step.
  struct lstm_cell_params_block weights = lstm_cell_trainable_params_block(cell->params, 0);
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
 * Check that the gates of a new cell with 50 inputs and 50 states aren't all open or all closed when each
 * input is 1. A sigmoid above 0.99 or below 0.01 is flat, and the cell wouldn't learn.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_starting_gates(void) {
  struct prng *prng = prng_create(21);
  struct lstm_cell *cell = lstm_cell_create(1, 50, 1, 50, 0.1, test_uniform, prng);
  prng_destroy(prng);
  struct vector *input = vector_create_with_value(50, 1.0);
  int status = (cell == NULL || input == NULL) ? 1 : lstm_cell_forward(cell, &input, 1);
  int flat_count = 0;
  for (int j = 0; j < 50 && status == 0; j++) {
    const struct lstm_cell_timestamp *step = cell->timestamps[0];
    double gates[] = {step->cache_f->items[j], step->cache_i->items[j], step->cache_o->items[j]};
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
  int is_created = 1;
  for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
    struct prng *prng = prng_create(seeds[i]);
    cells[i] = lstm_cell_create(1, 2, 1, 3, 0.1, test_uniform, prng);
    prng_destroy(prng);
    if (cells[i] == NULL) {
      is_created = 0;
    }
  }
  int is_same = is_created != 0 && test_params_are_same(cells[0]->params, cells[1]->params) != 0;
  int is_other = is_created != 0 && test_params_are_same(cells[0]->params, cells[2]->params) == 0;
  for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++) {
    lstm_cell_destroy(cells[i]);
  }
  int failures = unit_test_report("the same seed", is_same, "gives the same cell");
  failures += unit_test_report("another seed", is_other, "gives another cell");
  return failures;
}

/**
 * A call of lstm_cell_create() that is refused. Each differs in one thing from a call that is accepted.
 */
struct refused_cell {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The number of steps.
   *
   * @var int units.
   */
  int units;

  /**
   * The size of an input.
   *
   * @var int input_size.
   */
  int input_size;

  /**
   * The size of an output.
   *
   * @var int output_size.
   */
  int output_size;

  /**
   * The size of the states.
   *
   * @var int states_size.
   */
  int states_size;

  /**
   * The learning rate.
   *
   * @var double learning_rate.
   */
  double learning_rate;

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
  {"no step", 0, 1, 1, 1, 0.1, "A cell's sizes"},
  {"no input", 1, 0, 1, 1, 0.1, "A cell's sizes"},
  {"no output", 1, 1, 0, 1, 0.1, "A cell's sizes"},
  {"no state", 1, 1, 1, 0, 0.1, "A cell's sizes"},
  {"input_size + states_size is too large for an int", 1, INT_MAX, 1, 1, 0.1, "A cell's sizes"},
  {"a negative learning rate", 1, 1, 1, 1, -0.1, "A cell's learning rate"},
  {"a learning rate that isn't a number", 1, 1, 1, 1, NAN, "A cell's learning rate"},
  {"an infinite learning rate", 1, 1, 1, 1, INFINITY, "A cell's learning rate"},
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
    struct lstm_cell *cell = lstm_cell_create(refused->units, refused->input_size, refused->output_size, refused->states_size, refused->learning_rate, give_quarters, &given_count);
    failures += test_log_expect(refused->name, cell == NULL, refused->reason);
    lstm_cell_destroy(cell);
  }

  // The largest sum that fits is no reason to refuse. Every request after the first one fails, so the
  // cell never gets that much memory.
  struct allocator_counter *counter = test_memory_counter();
  allocator_counter_fail_from(counter, 2);
  struct lstm_cell *largest = lstm_cell_create_zeros(1, INT_MAX - 1, 1, 1, 0.1);
  allocator_counter_fail_none(counter);
  failures += test_log_expect("input_size + states_size is the largest int", largest == NULL, "There is no memory");
  lstm_cell_destroy(largest);
  struct lstm_cell *no_generator = lstm_cell_create(1, 1, 1, 1, 0.1, NULL, NULL);
  failures += test_log_expect("no generator", no_generator == NULL, "A new cell needs a generator");
  lstm_cell_destroy(no_generator);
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
  FAULT_WEIGHT_TOO_LARGE,
  FAULT_LOSS_TOO_LARGE,
  FAULT_RATE_TOO_LARGE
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
  {"no cell", FAULT_NO_CELL, LSTM_OUTPUT_NUMBER, "A sequence needs a cell"},
  {"no inputs", FAULT_NO_INPUTS, LSTM_OUTPUT_NUMBER, "A sequence needs a cell"},
  {"no step", FAULT_NO_STEP, LSTM_OUTPUT_NUMBER, "A sequence needs a cell"},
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
  {"weights that are too large", FAULT_WEIGHT_TOO_LARGE, LSTM_OUTPUT_NUMBER, "The output of a step"},
  {"a loss that is too large", FAULT_LOSS_TOO_LARGE, LSTM_OUTPUT_NUMBER, "The loss isn't a finite number"},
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
  int capacity = (*vector)->capacity;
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
  } else if (fault == FAULT_WEIGHT_TOO_LARGE) {
    cell->params->b_y->items[0] = 1.7e308;
    (void)matrix_fill(cell->params->w_y, 1.7e308);
    (void)vector_fill(cell->params->b_c, 1000.0);
    (void)vector_fill(cell->params->b_i, 1000.0);
    (void)vector_fill(cell->params->b_o, 1000.0);
  } else if (fault == FAULT_LOSS_TOO_LARGE) {
    cell->params->b_y->items[0] = 1e200;
  } else if (fault == FAULT_RATE_TOO_LARGE) {
    cell->learning_rate = 1.7e308;
    cell->params->b_y->items[0] = 100.0;
  } else {
    // The caller brings the others.
  }
}

/**
 * Check one training that is refused: it says why, and no weight changes. Without the fault, the same
 * training is accepted.
 *
 * @param const struct refused_training *refused
 *   The training.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_training(const struct refused_training *refused) {
  struct prng *prng = prng_create(40);
  struct lstm_cell *cell = lstm_cell_create(1, 2, 2, 3, 0.1, test_uniform, prng);
  struct lstm_cell *copy = lstm_cell_create(1, 2, 2, 3, 0.1, test_uniform, prng);
  if (cell == NULL || copy == NULL) {
    lstm_cell_destroy(cell);
    lstm_cell_destroy(copy);
    prng_destroy(prng);
    return unit_test_report(refused->name, 0, "the cells can be created");
  }
  cell->output_kind = refused->kind;
  struct test_sequence *sequence = test_sequence_create(cell, 3, 0, prng);
  prng_destroy(prng);

  // The training without the fault. test_log_expect() below would see a message of it.
  struct lstm_cell_training_result *accepted = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 3);
  int is_accepted = accepted != NULL;
  lstm_cell_training_result_destroy(accepted);

  // The fault, and a copy of the weights.
  bring_fault(refused->fault, cell, sequence);
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    struct lstm_cell_params_block weights = lstm_cell_trainable_params_block(cell->params, index);
    struct lstm_cell_params_block copied = lstm_cell_trainable_params_block(copy->params, index);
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
  lstm_cell_training_result_destroy(result);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  lstm_cell_destroy(copy);
  return failures;
}

/**
 * Check the refusals of the other functions: a missing cell or gradient, and a backward pass without a
 * forward pass.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_other_refusals(void) {
  struct prng *prng = prng_create(41);
  struct lstm_cell *cell = lstm_cell_create(2, 1, 1, 2, 0.1, test_uniform, prng);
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
  failures += test_log_expect("a forward pass without a step", forward_status, "A sequence needs a cell");

  // A forward pass that fails leaves no sequence, also when there was one before.
  forward_status = lstm_cell_forward(cell, sequence->inputs, 2);
  gradients = lstm_cell_backward(cell, NULL);
  failures += test_log_expect("a backward pass without expected outputs", gradients == NULL, "There are no expected outputs");
  double weight = cell->params->b_y->items[0];
  cell->params->b_y->items[0] = INFINITY;
  int failed_status = lstm_cell_forward(cell, sequence->inputs, 2);
  failures += test_log_expect("a forward pass with an infinite weight", forward_status == 0 && failed_status == 1, "The output of a step");
  cell->params->b_y->items[0] = weight;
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
  struct lstm_cell *cell = lstm_cell_create(1, 2, 2, 3, 0.5, test_uniform, prng);
  struct lstm_cell *untouched = lstm_cell_create(1, 2, 2, 3, 0.5, test_uniform, same_prng);
  int failures = unit_test_report("the gradient of another cell", cell != NULL && untouched != NULL, "the cells can be created");
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]) && failures == 0; i++) {
    struct lstm_cell *other = lstm_cell_create(1, sizes[i][0], sizes[i][1], sizes[i][2], 0.5, test_uniform, prng);
    int status = (other == NULL) ? 0 : lstm_cell_update_trainable_params(cell, other->params);
    failures += test_log_expect(names[i], status, "The gradient comes from a cell of other sizes");
    lstm_cell_destroy(other);
  }

  // The parameters of a cell of the same sizes can be a gradient.
  int is_same = failures == 0 && test_params_are_same(cell->params, untouched->params) != 0;
  int status = (is_same != 0) ? lstm_cell_update_trainable_params(cell, untouched->params) : 1;
  failures += unit_test_report("the gradient of another cell", status == 0, "it is taken when the sizes are the same, and no refusal changed a weight");
  lstm_cell_destroy(cell);
  lstm_cell_destroy(untouched);
  prng_destroy(prng);
  prng_destroy(same_prng);
  return failures;
}

/**
 * Check that the steps are used again: a cell with room for one step and one with room for all give the
 * same weights, bit for bit, after sequences that get longer and shorter.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_reused_steps(void) {
  const int step_counts[] = {3, 7, 2, 7, 1};
  const int first_answers[] = {0, 5, 0, 0, 0};
  struct prng *prng = prng_create(50);
  struct prng *same_prng = prng_create(50);
  struct lstm_cell *small = lstm_cell_create(1, 2, 2, 3, 0.5, test_uniform, prng);
  struct lstm_cell *large = lstm_cell_create(7, 2, 2, 3, 0.5, test_uniform, same_prng);
  int is_right = small != NULL && large != NULL;
  for (size_t i = 0; i < sizeof(step_counts) / sizeof(step_counts[0]) && is_right != 0; i++) {
    struct test_sequence *sequence = test_sequence_create(small, step_counts[i], first_answers[i], prng);
    struct lstm_cell_training_result *first = lstm_cell_train(small, sequence->inputs, sequence->outputs, step_counts[i]);
    struct lstm_cell_training_result *second = lstm_cell_train(large, sequence->inputs, sequence->outputs, step_counts[i]);
    is_right = first != NULL && second != NULL && test_params_are_same(small->params, large->params) != 0;
    lstm_cell_training_result_destroy(first);
    lstm_cell_training_result_destroy(second);
    test_sequence_destroy(sequence);
  }
  int failures = unit_test_report("sequences of 3, 7, 2, 7 and 1 steps", is_right, "the cell's room for steps changes no weight");
  failures += unit_test_report("the cell has the longest sequence's steps", is_right != 0 && small->units == 7 && small->step_count == 1, "and knows how many the last one had");
  lstm_cell_destroy(small);
  lstm_cell_destroy(large);
  prng_destroy(prng);
  prng_destroy(same_prng);
  return failures;
}

/**
 * Check that a sequence starts from the states before the first step, and that a reset and a training
 * make them zero.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_first_states(void) {
  struct prng *prng = prng_create(60);
  struct lstm_cell *cell = lstm_cell_create(2, 1, 1, 2, 0.1, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 2, 0, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("the first states", 0, "the cell and the sequence can be created");
  }
  int status = lstm_cell_forward(cell, sequence->inputs, 2);
  double without_memory = cell->timestamps[1]->output->items[0];
  cell->timestamps[0]->in_c->items[1] = 0.5;
  cell->timestamps[0]->in_h->items[0] = 0.5;
  status += lstm_cell_forward(cell, sequence->inputs, 2);
  double with_memory = cell->timestamps[1]->output->items[0];
  status += lstm_cell_reset(cell);
  status += lstm_cell_forward(cell, sequence->inputs, 2);
  double after_reset = cell->timestamps[1]->output->items[0];

  // A training runs the sequence with the weights from before its update.
  cell->timestamps[0]->in_c->items[1] = 0.5;
  cell->timestamps[0]->in_h->items[0] = 0.5;
  struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 2);
  double in_training = cell->timestamps[1]->output->items[0];
  int is_trained = result != NULL;
  lstm_cell_training_result_destroy(result);
  test_sequence_destroy(sequence);
  lstm_cell_destroy(cell);
  int failures = unit_test_report("the first states", status == 0 && with_memory != without_memory, "the sequence starts from them");
  int is_same = unit_test_is_same_number(after_reset, without_memory);
  failures += unit_test_report("a reset", status == 0 && is_same == 1, "makes them zero");
  is_same = unit_test_is_same_number(in_training, without_memory);
  failures += unit_test_report("a training", is_trained != 0 && is_same == 1, "makes them zero");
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
  struct lstm_cell *cell = lstm_cell_create(4, 2, 1, 4, 0.25, test_uniform, prng);
  struct test_sequence *sequence = (cell == NULL) ? NULL : test_sequence_create(cell, 4, 1, prng);
  prng_destroy(prng);
  if (sequence == NULL) {
    lstm_cell_destroy(cell);
    return unit_test_report("a training", 0, "the cell and the sequence can be created");
  }

  // One number of each block. The gradient stays in the cell after the update.
  double before[LSTM_CELL_PARAMS_BLOCK_COUNT];
  double expected[LSTM_CELL_PARAMS_BLOCK_COUNT];
  double after[LSTM_CELL_PARAMS_BLOCK_COUNT];
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    before[index] = lstm_cell_trainable_params_block(cell->params, index).values[0];
  }
  struct lstm_cell_training_result *first = lstm_cell_train(cell, sequence->inputs, sequence->outputs, 4);
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    double gradient = lstm_cell_trainable_params_block(cell->gradients, index).values[0];
    expected[index] = before[index] - (0.25 * gradient);
    after[index] = lstm_cell_trainable_params_block(cell->params, index).values[0];
  }
  int failures = unit_test_identical("a weight is the old one minus the gradient times the learning rate", after, expected, LSTM_CELL_PARAMS_BLOCK_COUNT);

  // Three random numbers are easy to learn by heart. The first step has no answer, and doesn't count.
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
 * Check updates at the end of the range of a double. The number that matters is the last one of its block.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_update_range(void) {
  struct prng prng;
  prng_seed(&prng, 43);
  struct lstm_cell *cell = lstm_cell_create(1, 1, 1, 2, 1.0, test_uniform, &prng);
  if (cell == NULL) {
    return unit_test_report("an update at the end of the range", 0, "the cell can be created");
  }

  // 1.5e308 + 1.5e308 is too large for a double.
  struct vector *bias = cell->params->b_o;
  struct vector *gradient = cell->gradients->b_o;
  bias->items[1] = 1.5e308;
  gradient->items[1] = -1.5e308;
  int status = lstm_cell_update_trainable_params(cell, cell->gradients);
  int failures = test_log_expect("an update over the end of the range", status, "An update would make a weight");
  failures += unit_test_report("an update over the end of the range", bias->items[1] == 1.5e308, "the weight stays");

  // 1.5e308 - 1.5e308 is 0.
  gradient->items[1] = 1.5e308;
  status = lstm_cell_update_trainable_params(cell, cell->gradients);
  failures += unit_test_report("an update from the end of the range", status == 0 && bias->items[1] == 0.0, "it is done");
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
  struct lstm_cell *cell = lstm_cell_create_zeros(1, 1, 1, 1, 0.0);
  struct vector *input = vector_create(1);
  struct vector *yes = vector_create_with_value(1, 1.0);
  struct vector *no = vector_create(1);
  struct lstm_cell_training_result *result = NULL;
  if (cell != NULL && input != NULL) {
    // Three of the four answers are a yes, and one step has none.
    cell->output_kind = LSTM_OUTPUT_YES_NO;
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
  failures += check_other_refusals();
  failures += check_other_sizes();
  failures += check_update_range();
  test_log_stop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
