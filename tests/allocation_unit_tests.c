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
 * @file allocation_unit_tests.c
 * @brief The tests of missing memory: each request fails in turn, nothing is left behind, and a
 *   training that fails changes no weight.
 */

#include <stdbool.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <num.h>
#include <test.h>
#include "../include/lstm_classes.h"
#include "allocation_unit_tests.h"
#include "samples.h"

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 1000

/**
 * The sizes of the sequences.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 3
#define CLASS_COUNT 2
#define SHORT_STEPS 2
#define LONG_STEPS 4

/**
 * How often an object asks for memory when its sequence gets longer: a cell once for each array of
 * its steps, a model for its cell and its own arrays, and a pair for both halves and what the
 * decoder reads.
 */
#define CELL_REQUESTS 5
#define MODEL_REQUESTS (CELL_REQUESTS + 4)
#define PAIR_REQUESTS (CELL_REQUESTS + MODEL_REQUESTS + 1)

/**
 * Two sequences, each with its expected output. They belong to no memory that is counted.
 */
struct sequences {

  /**
   * The numbers of the longer input. The shorter one has its first steps.
   *
   * @var double steps[LONG_STEPS * INPUT_SIZE].
   */
  double steps[LONG_STEPS * INPUT_SIZE];

  /**
   * The classes of the longer one. The shorter one has the first ones.
   *
   * @var double classes[LONG_STEPS * CLASS_COUNT].
   */
  double classes[LONG_STEPS * CLASS_COUNT];

  /**
   * The inputs.
   *
   * @var struct matrix inputs[2].
   */
  struct matrix inputs[2];

  /**
   * The expected outputs.
   *
   * @var struct matrix expected[2].
   */
  struct matrix expected[2];

  /**
   * Both, as a training takes them.
   *
   * @var struct lstm_example examples[2].
   */
  struct lstm_example examples[2];
};

/**
 * Fill the two sequences.
 *
 * @param struct sequences *sequences
 *   The sequences. They have to stay where they are, because their parts point into them.
 */
static void fill_sequences(struct sequences *sequences) {
  *sequences = (struct sequences){.steps = {0.5, -1.0, 0.25, 0.75, -0.5, 1.0, 0.0, -0.25}, .classes = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0}};
  static const size_t step_counts[] = {SHORT_STEPS, LONG_STEPS};
  for (size_t i = 0; i < 2; i++) {
    sequences->inputs[i] = (struct matrix){.items = sequences->steps, .row_count = step_counts[i], .column_count = INPUT_SIZE};
    sequences->expected[i] = (struct matrix){.items = sequences->classes, .row_count = step_counts[i], .column_count = CLASS_COUNT};
    sequences->examples[i] = (struct lstm_example){.input = &sequences->inputs[i], .expected = &sequences->expected[i]};
  }
}

/**
 * Create a cell.
 *
 * @param struct lstm_cell **cell_out
 *   Receives it, or NULL.
 *
 * @return enum lstm_status
 *   The status of its creation.
 */
static enum lstm_status create_cell(struct lstm_cell **cell_out) {
  // The generator needs no memory, so every request is the library's.
  struct prng prng = prng_start(5);
  const struct lstm_cell_shape shape = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE};
  return lstm_cell_create(&shape, prng_uniform, &prng, cell_out);
}

/**
 * Create a model of classes.
 *
 * @param struct lstm_model **model_out
 *   Receives it, or NULL.
 *
 * @return enum lstm_status
 *   The status of its creation.
 */
static enum lstm_status create_model(struct lstm_model **model_out) {
  struct prng prng = prng_start(5);
  const struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = CLASS_COUNT, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 0.01};
  return lstm_model_create(&options, prng_uniform, &prng, model_out);
}

/**
 * Create a pair.
 *
 * @param struct lstm_pair **pair_out
 *   Receives it, or NULL.
 *
 * @return enum lstm_status
 *   The status of its creation.
 */
static enum lstm_status create_pair(struct lstm_pair **pair_out) {
  struct prng prng = prng_start(5);
  const struct lstm_pair_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .class_count = CLASS_COUNT, .learning_rates = {.encoder = 0.5, .decoder = 0.5}, .gradient_limit = 1.0};
  return lstm_pair_create(&options, prng_uniform, &prng, pair_out);
}

/**
 * Give what a job says: no other status than these two may come out of it.
 *
 * @param enum lstm_status status
 *   The status of the first call that failed, or LSTM_OK.
 *
 * @return enum allocator_job_result
 *   The result.
 */
static enum allocator_job_result get_result(enum lstm_status status) {
  if (status == LSTM_OK) {
    return ALLOCATOR_JOB_DONE;
  }
  return (status == LSTM_NO_MEMORY) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_WRONG;
}

/**
 * Run two sequences through a new cell, the longer one second.
 *
 * @param void *context
 *   The struct sequences.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_cell(void *context) {
  const struct sequences *sequences = context;
  struct lstm_cell *cell = NULL;
  enum lstm_status status = create_cell(&cell);
  for (size_t i = 0; i < 2 && status == LSTM_OK; i++) {
    const struct lstm_forward_pass pass = {.input = &sequences->inputs[i]};
    status = lstm_cell_forward(cell, &pass);
  }
  lstm_cell_destroy(&cell);
  return get_result(status);
}

/**
 * Use each function of a new model that takes memory.
 *
 * @param void *context
 *   The struct sequences.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_model(void *context) {
  const struct sequences *sequences = context;
  struct lstm_model *model = NULL;
  struct matrix *prediction = NULL;
  struct lstm_measure measure;
  enum lstm_status status = create_model(&model);
  if (status == LSTM_OK) {
    status = lstm_model_predict(model, &sequences->inputs[0], &prediction);
  }
  if (status == LSTM_OK) {
    status = lstm_model_train(model, sequences->examples, 2, NULL);
  }
  if (status == LSTM_OK) {
    status = lstm_model_measure(model, sequences->examples, 2, &measure);
  }
  matrix_destroy(&prediction);
  lstm_model_destroy(&model);
  return get_result(status);
}

/**
 * Use each function of a new pair that takes memory.
 *
 * @param void *context
 *   The struct sequences.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_pair(void *context) {
  const struct sequences *sequences = context;
  struct lstm_pair *pair = NULL;
  struct matrix *answer = NULL;
  struct lstm_measure measure;
  enum lstm_status status = create_pair(&pair);
  if (status == LSTM_OK) {
    status = lstm_pair_predict(pair, LONG_STEPS, &sequences->inputs[0], &answer);
  }
  if (status == LSTM_OK) {
    status = lstm_pair_train(pair, sequences->examples, 2, NULL);
  }
  if (status == LSTM_OK) {
    status = lstm_pair_measure(pair, sequences->examples, 2, &measure);
  }
  matrix_destroy(&answer);
  lstm_pair_destroy(&pair);
  return get_result(status);
}

/**
 * Make a matrix of some classes.
 *
 * @param void *context
 *   Not read.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result convert_classes(void *context) {
  (void)context;
  static const size_t classes[] = {1, 0, 2};
  struct matrix *matrix = NULL;
  enum lstm_status status = lstm_classes_to_matrix(3, classes, 3, &matrix);
  matrix_destroy(&matrix);
  return get_result(status);
}

/**
 * Check that each request for memory that fails is noticed, and that nothing is left then.
 *
 * @param struct sequences *sequences
 *   The sequences.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_each_request(struct sequences *sequences) {
  static const char *const names[] = {"a cell", "a model", "a pair", "classes as a matrix"};
  static const allocator_job_function jobs[] = {use_cell, use_model, use_pair, convert_classes};
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(jobs) / sizeof(jobs[0]); i++) {
    const struct allocator_counter_job job = {.run = jobs[i], .context = sequences, .request_count = 0, .most_rounds = MOST_ROUNDS};
    struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &job);
    failures += unit_test_report(names[i], result.text, result.is_right);
  }
  return failures;
}

/**
 * Check that a cell runs its sequence again after one that had no memory, and that it asks for none
 * after its longest sequence.
 *
 * @param const struct sequences *sequences
 *   The sequences.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_cell_memory(const struct sequences *sequences) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_cell *cell = NULL;
  double ones[LONG_STEPS * STATES_SIZE];
  num_fill(1.0, ones, LONG_STEPS * STATES_SIZE);
  const struct matrix d_hidden_states[] = {{.items = ones, .row_count = SHORT_STEPS, .column_count = STATES_SIZE}, {.items = ones, .row_count = LONG_STEPS, .column_count = STATES_SIZE}};
  const struct lstm_forward_pass passes[] = {{.input = &sequences->inputs[0]}, {.input = &sequences->inputs[1]}};
  const struct lstm_backward_pass backward_passes[] = {{.d_hidden_states = &d_hidden_states[0]}, {.d_hidden_states = &d_hidden_states[1]}};
  enum lstm_status create_status = create_cell(&cell);
  enum lstm_status short_status = lstm_cell_forward(cell, &passes[0]);
  allocator_counter_fail_from(counter, 1);
  enum lstm_status long_status = lstm_cell_forward(cell, &passes[1]);
  allocator_counter_fail_none(counter);
  enum lstm_status again_status = lstm_cell_forward(cell, &passes[0]);
  size_t failures = unit_test_report("a cell without memory for a longer sequence", "the shorter one runs", create_status == LSTM_OK && short_status == LSTM_OK);
  failures += sample_check_status("a cell without memory for a longer sequence: the status", long_status, LSTM_NO_MEMORY);
  failures += sample_check_status("a cell without memory for a longer sequence: the shorter one again", again_status, LSTM_OK);

  // Now with memory, and then both sequences forward and backward.
  enum lstm_status status = lstm_cell_forward(cell, &passes[1]);
  size_t calls_before = allocator_counter_calls(counter);
  for (size_t i = 0; i < 4 && status == LSTM_OK; i++) {
    status = lstm_cell_forward(cell, &passes[i % 2]);
    if (status == LSTM_OK) {
      status = lstm_cell_backward(cell, &backward_passes[i % 2]);
    }
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  failures += sample_check_status("forward and backward after the longest sequence: the status", status, LSTM_OK);
  failures += unit_test_size("forward and backward after the longest sequence: the requests", call_count, 0);
  lstm_cell_destroy(&cell);
  return failures;
}

/**
 * Check that a model without enough memory for a longer sequence still runs the shorter one, with
 * the same result, whatever request fails.
 *
 * @param const struct sequences *sequences
 *   The sequences.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_model_memory(const struct sequences *sequences) {
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t failed_count = 0;
  size_t same_count = 0;
  enum lstm_status status = LSTM_NO_MEMORY;
  while (status == LSTM_NO_MEMORY && failed_count < MOST_ROUNDS) {
    struct lstm_model *model = NULL;
    struct matrix *first = NULL;
    struct matrix *longer = NULL;
    struct matrix *again = NULL;
    enum lstm_status create_status = create_model(&model);
    enum lstm_status first_status = lstm_model_predict(model, &sequences->inputs[0], &first);
    allocator_counter_fail_once(counter, failed_count + 1);
    status = lstm_model_predict(model, &sequences->inputs[1], &longer);
    allocator_counter_fail_none(counter);
    enum lstm_status again_status = lstm_model_predict(model, &sequences->inputs[0], &again);
    bool has_both = (create_status == LSTM_OK && first_status == LSTM_OK && again_status == LSTM_OK);
    bool is_same = (has_both && num_largest_distance(first->items, again->items, SHORT_STEPS * CLASS_COUNT) == 0.0);
    failed_count += (status == LSTM_NO_MEMORY) ? 1 : 0;
    same_count += (status == LSTM_NO_MEMORY && is_same) ? 1 : 0;
    matrix_destroy(&first);
    matrix_destroy(&longer);
    matrix_destroy(&again);
    lstm_model_destroy(&model);
  }
  size_t failures = unit_test_report("a model without memory for a longer sequence", "it runs when nothing fails", status == LSTM_OK && failed_count > 3);
  return failures + unit_test_size("a model without memory for a longer sequence: the shorter one as before", same_count, failed_count);
}

/**
 * One object of each kind, of which a test uses one.
 */
struct objects {

  /**
   * A cell.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * A model of classes.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * A pair.
   *
   * @var struct lstm_pair *pair.
   */
  struct lstm_pair *pair;
};

/**
 * Runs an example through one of the objects, without any memory but that for its steps.
 *
 * @param struct objects *objects
 *   The objects.
 * @param const struct lstm_example *example
 *   The example.
 * @param double *number_out
 *   Receives a number that depends on every step.
 *
 * @return enum lstm_status
 *   The status of the call.
 */
typedef enum lstm_status (*run_function)(struct objects *objects, const struct lstm_example *example, double *number_out);

/**
 * Run an example through the cell. It fits run_function.
 *
 * @param struct objects *objects
 *   The objects.
 * @param const struct lstm_example *example
 *   The example, whose input is read.
 * @param double *number_out
 *   Receives a number of the last hidden state.
 *
 * @return enum lstm_status
 *   The status of the call.
 */
static enum lstm_status run_cell(struct objects *objects, const struct lstm_example *example, double *number_out) {
  const struct lstm_forward_pass pass = {.input = example->input};
  enum lstm_status status = lstm_cell_forward(objects->cell, &pass);
  if (status == LSTM_OK) {
    *number_out = lstm_cell_view_step(objects->cell, LSTM_STEP_HIDDEN_STATE, example->input->row_count - 1)[0];
  }
  return status;
}

/**
 * Measure an example with the model. It fits run_function.
 *
 * @param struct objects *objects
 *   The objects.
 * @param const struct lstm_example *example
 *   The example.
 * @param double *number_out
 *   Receives the loss.
 *
 * @return enum lstm_status
 *   The status of the call.
 */
static enum lstm_status run_model(struct objects *objects, const struct lstm_example *example, double *number_out) {
  struct lstm_measure measure = {.loss = 0.0};
  enum lstm_status status = lstm_model_measure(objects->model, example, 1, &measure);
  *number_out = measure.loss;
  return status;
}

/**
 * Measure an example with the pair. It fits run_function.
 *
 * @param struct objects *objects
 *   The objects.
 * @param const struct lstm_example *example
 *   The example.
 * @param double *number_out
 *   Receives the loss.
 *
 * @return enum lstm_status
 *   The status of the call.
 */
static enum lstm_status run_pair(struct objects *objects, const struct lstm_example *example, double *number_out) {
  struct lstm_measure measure = {.loss = 0.0};
  enum lstm_status status = lstm_pair_measure(objects->pair, example, 1, &measure);
  *number_out = measure.loss;
  return status;
}

/**
 * Check that an object still runs its shorter sequence, with the same result, while there is no
 * memory at all: every request fails from the first, the second, or a later one of a longer
 * sequence on.
 *
 * @param const struct sequences *sequences
 *   The sequences.
 * @param const char *name
 *   What the object is called.
 * @param run_function run
 *   The function that uses it.
 * @param size_t request_count
 *   How many requests the longer sequence has.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_short_sequence(const struct sequences *sequences, const char *name, run_function run, size_t request_count) {
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t refused_count = 0;
  size_t same_count = 0;
  for (size_t request = 1; request <= request_count; request++) {
    struct objects objects = {.cell = NULL, .model = NULL, .pair = NULL};
    double first = 0.0;
    double longer = 0.0;
    double again = 0.0;
    bool is_created = (create_cell(&objects.cell) == LSTM_OK && create_model(&objects.model) == LSTM_OK && create_pair(&objects.pair) == LSTM_OK);
    enum lstm_status first_status = run(&objects, &sequences->examples[0], &first);
    allocator_counter_fail_from(counter, request);
    enum lstm_status longer_status = run(&objects, &sequences->examples[1], &longer);
    enum lstm_status again_status = run(&objects, &sequences->examples[0], &again);
    allocator_counter_fail_none(counter);
    bool has_both = (is_created && first_status == LSTM_OK && again_status == LSTM_OK);
    refused_count += (longer_status == LSTM_NO_MEMORY) ? 1 : 0;
    same_count += (has_both && first == again) ? 1 : 0;
    lstm_cell_destroy(&objects.cell);
    lstm_model_destroy(&objects.model);
    lstm_pair_destroy(&objects.pair);
  }
  sample_begin_case("no memory at all after a short sequence", name);
  size_t failures = unit_test_size("the longer ones that are refused", refused_count, request_count);
  failures += unit_test_size("the shorter ones that run as before", same_count, request_count);
  unit_test_end_case();
  return failures;
}

/**
 * Check that a training without enough memory changes no weight of a model, that the next one
 * works, and that later ones ask for nothing.
 *
 * @param const struct sequences *sequences
 *   The sequences.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_model_training(const struct sequences *sequences) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_model *model = NULL;
  struct lstm_model *untouched = NULL;
  enum lstm_status status = create_model(&model);
  enum lstm_status untouched_status = create_model(&untouched);
  const struct sample_numbers before = sample_model_weights(model);
  size_t failures = unit_test_report("two models of the same seed", "they are created", status == LSTM_OK && untouched_status == LSTM_OK);

  // Each request of the first training fails in turn, until none does.
  size_t failed_count = 0;
  size_t unchanged_count = 0;
  status = LSTM_NO_MEMORY;
  while (status == LSTM_NO_MEMORY && failed_count < MOST_ROUNDS) {
    allocator_counter_fail_once(counter, failed_count + 1);
    status = lstm_model_train(model, sequences->examples, 2, NULL);
    allocator_counter_fail_none(counter);
    const struct sample_numbers after = sample_model_weights(model);
    failed_count += (status == LSTM_NO_MEMORY) ? 1 : 0;
    unchanged_count += (status == LSTM_NO_MEMORY && sample_are_same(&after, &before)) ? 1 : 0;
  }
  untouched_status = lstm_model_train(untouched, sequences->examples, 2, NULL);
  const struct sample_numbers weights = sample_model_weights(model);
  const struct sample_numbers untouched_weights = sample_model_weights(untouched);
  failures += unit_test_report("trainings of a model without enough memory", "the last one works", status == LSTM_OK && untouched_status == LSTM_OK && failed_count > 0);
  failures += unit_test_size("trainings of a model without enough memory: those that change no weight", unchanged_count, failed_count);
  failures += unit_test_identical("the training of a model after them", weights.items, untouched_weights.items, weights.count);
  size_t calls_before = allocator_counter_calls(counter);
  for (size_t update = 0; update < 100 && status == LSTM_OK; update++) {
    status = lstm_model_train(model, sequences->examples, 2, NULL);
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  failures += sample_check_status("100 more trainings of a model: the status", status, LSTM_OK);
  failures += unit_test_size("100 more trainings of a model: the requests", call_count, 0);
  lstm_model_destroy(&model);
  lstm_model_destroy(&untouched);
  return failures;
}

/**
 * Check the same for a pair.
 *
 * @param const struct sequences *sequences
 *   The sequences.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_pair_training(const struct sequences *sequences) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_pair *pair = NULL;
  struct lstm_pair *untouched = NULL;
  enum lstm_status status = create_pair(&pair);
  enum lstm_status untouched_status = create_pair(&untouched);
  const struct sample_numbers before = sample_pair_weights(pair);
  size_t failures = unit_test_report("two pairs of the same seed", "they are created", status == LSTM_OK && untouched_status == LSTM_OK);
  size_t failed_count = 0;
  size_t unchanged_count = 0;
  status = LSTM_NO_MEMORY;
  while (status == LSTM_NO_MEMORY && failed_count < MOST_ROUNDS) {
    allocator_counter_fail_once(counter, failed_count + 1);
    status = lstm_pair_train(pair, sequences->examples, 2, NULL);
    allocator_counter_fail_none(counter);
    const struct sample_numbers after = sample_pair_weights(pair);
    failed_count += (status == LSTM_NO_MEMORY) ? 1 : 0;
    unchanged_count += (status == LSTM_NO_MEMORY && sample_are_same(&after, &before)) ? 1 : 0;
  }
  untouched_status = lstm_pair_train(untouched, sequences->examples, 2, NULL);
  const struct sample_numbers weights = sample_pair_weights(pair);
  const struct sample_numbers untouched_weights = sample_pair_weights(untouched);
  failures += unit_test_report("trainings of a pair without enough memory", "the last one works", status == LSTM_OK && untouched_status == LSTM_OK && failed_count > 0);
  failures += unit_test_size("trainings of a pair without enough memory: those that change no weight", unchanged_count, failed_count);
  failures += unit_test_identical("the training of a pair after them", weights.items, untouched_weights.items, weights.count);
  size_t calls_before = allocator_counter_calls(counter);
  for (size_t update = 0; update < 100 && status == LSTM_OK; update++) {
    status = lstm_pair_train(pair, sequences->examples, 2, NULL);
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  failures += sample_check_status("100 more trainings of a pair: the status", status, LSTM_OK);
  failures += unit_test_size("100 more trainings of a pair: the requests", call_count, 0);
  lstm_pair_destroy(&pair);
  lstm_pair_destroy(&untouched);
  return failures;
}

/** {@inheritdoc} */
size_t run_allocation_unit_tests(void) {
  struct sequences sequences;
  fill_sequences(&sequences);
  size_t failures = check_each_request(&sequences);
  failures += check_cell_memory(&sequences);
  failures += check_model_memory(&sequences);
  failures += check_short_sequence(&sequences, "a cell", run_cell, CELL_REQUESTS);
  failures += check_short_sequence(&sequences, "a model", run_model, MODEL_REQUESTS);
  failures += check_short_sequence(&sequences, "a pair", run_pair, PAIR_REQUESTS);
  failures += check_model_training(&sequences);
  failures += check_pair_training(&sequences);
  return failures;
}
