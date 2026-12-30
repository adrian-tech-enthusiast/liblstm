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
 * @brief The tests of missing memory: each request of a training fails once, and a training after
 *   the longest sequence asks for none.
 */

#include <stdlib.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_model.h"
#include "allocation_unit_tests.h"
#include "test_log.h"
#include "test_sequence.h"

/**
 * More rounds than any job here has requests.
 */
#define MOST_ROUNDS 1000

/**
 * The steps of the short and of the long sequence.
 */
#define SHORT_STEPS 2
#define LONG_STEPS 4

/**
 * The two sequences that the job trains with.
 */
struct training_job {

  /**
   * The short one, which is longer than the one step that a new cell has.
   *
   * @var struct test_sequence *short_sequence.
   */
  struct test_sequence *short_sequence;

  /**
   * The long one, which needs more steps still.
   *
   * @var struct test_sequence *long_sequence.
   */
  struct test_sequence *long_sequence;
};

/**
 * Create a cell that the sequences of this file fit.
 *
 * @return struct lstm_cell*
 *   The cell; otherwise NULL.
 */
static struct lstm_cell* create_cell(void) {
  // The generator needs no memory, so every request is the library's.
  struct test_generator generator = {.seed = 5, .given_count = 0};
  const struct lstm_cell_options options = {.input_size = 2, .states_size = 3, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5};
  return lstm_cell_create(&options, test_generator_next, &generator);
}

/**
 * Create a cell, train it with both sequences, and free it.
 *
 * @param void *context
 *   The sequences, a struct training_job.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result train_new_cell(void *context) {
  const struct training_job *job = context;
  struct lstm_cell *cell = create_cell();
  if (cell == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct lstm_cell_training_result *first = lstm_cell_train(cell, job->short_sequence->inputs, job->short_sequence->outputs, SHORT_STEPS);
  struct lstm_cell_training_result *second = lstm_cell_train(cell, job->long_sequence->inputs, job->long_sequence->outputs, LONG_STEPS);
  int is_missing = first == NULL || second == NULL;
  lstm_cell_training_result_destroy(first);
  lstm_cell_training_result_destroy(second);
  lstm_cell_destroy(cell);
  return (is_missing != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Check that each request that fails is noticed, and that nothing is left then.
 *
 * @param struct training_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_each_request(struct training_job *job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = train_new_cell, .context = job, .request_count = 0, .most_rounds = MOST_ROUNDS};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  return unit_test_report("creating and training a cell", is_right, text);
}

/**
 * Check that a training that fails for a lack of memory changes no weight, and that the cell can
 * still be trained as if nothing had happened.
 *
 * @param const struct training_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failed_training(const struct training_job *job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_cell *cell = create_cell();
  struct lstm_cell *untouched = create_cell();
  int is_right = cell != NULL && untouched != NULL;

  // Each request of the first training with the long sequence fails in turn, until none does.
  struct lstm_cell_training_result *result = NULL;
  size_t failed_count = 0;
  while (is_right != 0 && result == NULL) {
    allocator_counter_fail_once(counter, failed_count + 1);
    result = lstm_cell_train(cell, job->long_sequence->inputs, job->long_sequence->outputs, LONG_STEPS);
    allocator_counter_fail_none(counter);
    if (result == NULL) {
      failed_count++;
      is_right = test_params_are_same(cell->params, untouched->params) && failed_count < MOST_ROUNDS;
    }
  }
  lstm_cell_training_result_destroy(result);

  // Now it has been trained once, like the other one.
  if (is_right != 0) {
    result = lstm_cell_train(untouched, job->long_sequence->inputs, job->long_sequence->outputs, LONG_STEPS);
    is_right = result != NULL && failed_count > 0 && test_params_are_same(cell->params, untouched->params);
    lstm_cell_training_result_destroy(result);
  }
  lstm_cell_destroy(cell);
  lstm_cell_destroy(untouched);
  return unit_test_report("a training without enough memory", is_right, "it changes no weight, and the next one works");
}

/**
 * Create a cell, run and train it with the long sequence, and stop at the first failure.
 *
 * @param void *context
 *   The sequences, a struct training_job.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_cell(void *context) {
  const struct training_job *job = context;
  struct lstm_cell *cell = create_cell();
  if (cell == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct lstm_cell_training_result *result = NULL;
  if (lstm_cell_forward(cell, job->long_sequence->inputs, LONG_STEPS) == 0) {
    result = lstm_cell_train(cell, job->long_sequence->inputs, job->long_sequence->outputs, LONG_STEPS);
  }
  enum allocator_job_result end = (result == NULL) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
  lstm_cell_training_result_destroy(result);
  lstm_cell_destroy(cell);
  return end;
}

/**
 * Check that a cell asks for no memory when a sequence isn't longer than one before it.
 *
 * @param const struct training_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_requests(const struct training_job *job) {
  const struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_cell *cell = create_cell();
  int status = (cell == NULL) ? 1 : lstm_cell_forward(cell, job->long_sequence->inputs, LONG_STEPS);

  // The same three functions again, with both sequences.
  size_t calls_before = allocator_counter_calls(counter);
  const struct test_sequence *sequences[] = {job->short_sequence, job->long_sequence};
  for (size_t i = 0; i < sizeof(sequences) / sizeof(sequences[0]) && status == 0; i++) {
    status = lstm_cell_forward(cell, sequences[i]->inputs, sequences[i]->step_count);
    const struct lstm_cell_trainable_params *gradients = lstm_cell_backward(cell, sequences[i]->outputs);
    status += lstm_cell_update_trainable_params(cell, gradients);
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  lstm_cell_destroy(cell);
  return unit_test_report("forward, backward and update", status == 0 && call_count == 0, "they ask for no memory after the longest sequence");
}

/**
 * The two sequences as a model reads them.
 */
struct model_job {

  /**
   * The input of the short sequence, and of the long one.
   *
   * @var struct matrix *inputs[2].
   */
  struct matrix *inputs[2];

  /**
   * The expected output of each.
   *
   * @var struct matrix *expected[2].
   */
  struct matrix *expected[2];
};

/**
 * Create a model that the sequences of this file fit.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL.
 */
static struct lstm_model* create_model(void) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 3, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5, .gradient_limit = 0.01};
  struct test_generator generator = {.seed = 5, .given_count = 0};
  return lstm_model_create(&options, test_generator_next, &generator);
}

/**
 * Create a model, predict one sequence, train with both, and free everything.
 *
 * @param void *context
 *   The sequences, a struct model_job.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result train_new_model(void *context) {
  const struct model_job *job = context;
  struct lstm_model *model = create_model();
  if (model == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct matrix *prediction = lstm_model_predict(model, job->inputs[0]);
  int status = lstm_model_train(model, job->inputs, job->expected, 2, NULL);
  int is_missing = status != 0 || prediction == NULL;
  matrix_destroy(prediction);
  lstm_model_destroy(model);
  return (is_missing != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Create a model, predict one sequence, train with both, and stop at the first failure.
 *
 * @param void *context
 *   The sequences, a struct model_job.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result use_model(void *context) {
  const struct model_job *job = context;
  struct lstm_model *model = create_model();
  if (model == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  struct matrix *prediction = lstm_model_predict(model, job->inputs[0]);
  int status = (prediction == NULL) ? 1 : lstm_model_train(model, job->inputs, job->expected, 2, NULL);
  matrix_destroy(prediction);
  lstm_model_destroy(model);
  return (status != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Check that a model's training that fails for a lack of memory changes no weight, and that the
 * next one works as if nothing had happened.
 *
 * @param const struct model_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_failed_model_training(const struct model_job *job) {
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_model *model = create_model();
  struct lstm_model *untouched = create_model();
  int is_right = model != NULL && untouched != NULL;

  // Each request of the first training fails in turn, until none does.
  int status = 1;
  size_t failed_count = 0;
  while (is_right != 0 && status != 0) {
    allocator_counter_fail_once(counter, failed_count + 1);
    status = lstm_model_train(model, job->inputs, job->expected, 2, NULL);
    allocator_counter_fail_none(counter);
    if (status != 0) {
      failed_count++;
      is_right = test_params_are_same(model->cell->params, untouched->cell->params) && failed_count < MOST_ROUNDS;
    }
  }
  if (is_right != 0) {
    status = lstm_model_train(untouched, job->inputs, job->expected, 2, NULL);
    is_right = status == 0 && failed_count > 0 && test_params_are_same(model->cell->params, untouched->cell->params);
  }
  lstm_model_destroy(model);
  lstm_model_destroy(untouched);
  return unit_test_report("a model's training without enough memory", is_right, "it changes no weight, and the next one works");
}

/**
 * Check that a model asks for no memory in any training after the first one with the longest
 * sequence.
 *
 * @param const struct model_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_no_model_requests(const struct model_job *job) {
  const struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_model *model = create_model();
  int status = (model == NULL) ? 1 : lstm_model_train(model, job->inputs, job->expected, 2, NULL);
  size_t calls_before = allocator_counter_calls(counter);
  for (int update = 0; update < 100 && status == 0; update++) {
    status = lstm_model_train(model, job->inputs, job->expected, 2, NULL);
  }
  size_t call_count = allocator_counter_calls(counter) - calls_before;
  lstm_model_destroy(model);
  return unit_test_report("100 more trainings of a model", status == 0 && call_count == 0, "they ask for no memory");
}

/**
 * Check a model with too little memory, and with enough.
 *
 * @param const struct training_job *job
 *   The sequences.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_model(const struct training_job *job) {
  struct model_job model_job = {
    .inputs = {test_matrix_from_vectors(job->short_sequence->inputs, 0, SHORT_STEPS), test_matrix_from_vectors(job->long_sequence->inputs, 0, LONG_STEPS)},
    .expected = {test_matrix_from_vectors(job->short_sequence->outputs, 0, SHORT_STEPS), test_matrix_from_vectors(job->long_sequence->outputs, 0, LONG_STEPS)},
  };
  int missing_count = 0;
  for (size_t i = 0; i < 2; i++) {
    missing_count += (model_job.inputs[i] == NULL || model_job.expected[i] == NULL) ? 1 : 0;
  }
  int failures = 0;
  if (missing_count > 0) {
    failures += unit_test_report("a model without enough memory", 0, "the matrices can be created");
  } else {
    struct allocator_counter *counter = allocator_counter_of_program();
    const struct allocator_counter_job counted_job = {.run = train_new_model, .context = &model_job, .request_count = 0, .most_rounds = MOST_ROUNDS};
    char text[ALLOCATOR_COUNTER_TEXT_SIZE];
    int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
    failures += unit_test_report("creating, training and asking a model", is_right, text);
    failures += test_log_expect_each_time("a model says that the memory is missing", use_model, &model_job);
    failures += check_failed_model_training(&model_job);
    failures += check_no_model_requests(&model_job);
  }
  for (size_t i = 0; i < 2; i++) {
    matrix_destroy(model_job.inputs[i]);
    matrix_destroy(model_job.expected[i]);
  }
  return failures;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct prng *prng = prng_create(6);
  struct lstm_cell *cell = create_cell();
  struct training_job job = {.short_sequence = NULL, .long_sequence = NULL};
  if (prng != NULL && cell != NULL) {
    job.short_sequence = test_sequence_create(cell, SHORT_STEPS, 0, prng);
    job.long_sequence = test_sequence_create(cell, LONG_STEPS, 0, prng);
  }
  int failures = 0;
  if (job.short_sequence == NULL || job.long_sequence == NULL) {
    failures += unit_test_report("missing memory", 0, "the sequences can be created");
  } else {
    failures += check_each_request(&job);
    failures += test_log_expect_each_time("a cell says that the memory is missing", use_cell, &job);
    failures += check_failed_training(&job);
    failures += check_no_requests(&job);
    failures += check_model(&job);
  }
  test_sequence_destroy(job.short_sequence);
  test_sequence_destroy(job.long_sequence);
  lstm_cell_destroy(cell);
  prng_destroy(prng);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
