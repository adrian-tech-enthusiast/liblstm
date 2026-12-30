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
 * @file lstm_learning_unit_tests.c
 * @brief The tests of what a model can learn: two tasks that nobody can solve without a memory.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <prng.h>
#include <test.h>
#include "../include/lstm.h"
#include "lstm_learning_unit_tests.h"
#include "test_sequence.h"

/**
 * How many sequences one update has.
 */
#define BATCH_SIZE 16

/**
 * How many new sequences a trained model is asked, and how many it must get right.
 */
#define QUESTION_COUNT 1000
#define LEAST_RIGHT 990

/**
 * The steps of the memory task: the bit to remember, and 9 steps that only disturb.
 */
#define MEMORY_STEPS 10

/**
 * The bits of the two numbers to add. The sum has one more, and a step for each.
 */
#define ADDEND_BITS 8
#define SUM_BITS 9

/**
 * How many pairs of numbers there are: 256 times 256.
 */
#define PAIR_COUNT 65536

/**
 * Of how many pairs one is kept out of the training.
 */
#define KEPT_OUT_EACH 5

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 128

/**
 * Something to learn. The writer of its sequences reads it, so its name stands here already.
 */
struct learning_task;

/**
 * Write a random sequence of a task into two matrices.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param int is_question
 *   1 for a sequence that the training must not see; otherwise 0.
 * @param struct prng *prng
 *   The generator.
 * @param struct matrix *input
 *   The input.
 * @param struct matrix *expected
 *   The expected output.
 */
typedef void (*sequence_writer_function)(const struct learning_task *task, int is_question, struct prng *prng, struct matrix *input, struct matrix *expected);

/**
 * Something to learn: the sequences, and how to train with them.
 */
struct learning_task {

  /**
   * What it is, for the name of its check.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The writer of its sequences.
   *
   * @var sequence_writer_function write.
   */
  sequence_writer_function write;

  /**
   * How many steps a sequence has.
   *
   * @var int step_count.
   */
  int step_count;

  /**
   * How many expected outputs a sequence has.
   *
   * @var int answer_count.
   */
  int answer_count;

  /**
   * The learning rate.
   *
   * @var double learning_rate.
   */
  double learning_rate;

  /**
   * How many updates the training has.
   *
   * @var int update_count.
   */
  int update_count;

  /**
   * For each pair of numbers, 1 when the training must not see it. NULL for a task without pairs.
   *
   * @var const unsigned char *kept_out.
   */
  const unsigned char *kept_out;
};

/**
 * The matrices of one update.
 */
struct batch {

  /**
   * The input of each sequence.
   *
   * @var struct matrix *inputs[BATCH_SIZE].
   */
  struct matrix *inputs[BATCH_SIZE];

  /**
   * The expected output of each sequence.
   *
   * @var struct matrix *expected[BATCH_SIZE].
   */
  struct matrix *expected[BATCH_SIZE];
};

/**
 * Write a sequence of the memory task.
 *
 * A step reads a random bit, and a mark that is 1 at the first step only. The answer, at the last
 * step, is the marked bit.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param int is_question
 *   Not read. There are a thousand sequences, and a model that knows them all has learned the same.
 * @param struct prng *prng
 *   The generator.
 * @param struct matrix *input
 *   The input.
 * @param struct matrix *expected
 *   The expected output.
 */
static void write_memory_sequence(const struct learning_task *task, int is_question, struct prng *prng, struct matrix *input, struct matrix *expected) {
  (void)task;
  (void)is_question;
  for (int step = 0; step < input->rows; step++) {
    uint64_t bit = prng_next_below(prng, 2);
    (void)matrix_set(input, step, 0, (double)bit);
    (void)matrix_set(input, step, 1, (step == 0) ? 1.0 : 0.0);
  }
  expected->items[0] = input->items[0];
}

/**
 * Write a sequence of the addition task: two numbers and their sum, one bit a step, the lowest
 * first.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param int is_question
 *   1 for a pair that is kept out of the training; 0 for one that isn't.
 * @param struct prng *prng
 *   The generator.
 * @param struct matrix *input
 *   The input.
 * @param struct matrix *expected
 *   The expected output.
 */
static void write_addition_sequence(const struct learning_task *task, int is_question, struct prng *prng, struct matrix *input, struct matrix *expected) {
  uint64_t pair = prng_next_below(prng, PAIR_COUNT);
  while (task->kept_out[pair] != is_question) {
    pair = prng_next_below(prng, PAIR_COUNT);
  }
  uint64_t first = pair >> ADDEND_BITS;
  uint64_t second = pair % (1U << ADDEND_BITS);
  uint64_t sum = first + second;
  for (int step = 0; step < SUM_BITS; step++) {
    (void)matrix_set(input, step, 0, (double)((first >> step) % 2));
    (void)matrix_set(input, step, 1, (double)((second >> step) % 2));
    (void)matrix_set(expected, step, 0, (double)((sum >> step) % 2));
  }
}

/**
 * Free the matrices of a batch.
 *
 * @param struct batch *batch
 *   The batch.
 */
static void free_batch(struct batch *batch) {
  for (int i = 0; i < BATCH_SIZE; i++) {
    matrix_destroy(batch->inputs[i]);
    matrix_destroy(batch->expected[i]);
  }
}

/**
 * Create the matrices of a batch.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param struct batch *batch
 *   The batch.
 *
 * @return int
 *   0 on success; otherwise 1. free_batch() frees it in both cases.
 */
static int create_batch(const struct learning_task *task, struct batch *batch) {
  int missing_count = 0;
  for (int i = 0; i < BATCH_SIZE; i++) {
    batch->inputs[i] = matrix_create(task->step_count, 2);
    batch->expected[i] = matrix_create(task->answer_count, 1);
    missing_count += (batch->inputs[i] == NULL || batch->expected[i] == NULL) ? 1 : 0;
  }
  return (missing_count == 0) ? 0 : 1;
}

/**
 * Count the new sequences that a model gets right, each answer of them on the right side of 0.5.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param struct lstm_model *model
 *   The model.
 * @param struct batch *batch
 *   The matrices to work with.
 * @param struct prng *prng
 *   The generator.
 *
 * @return int
 *   How many of QUESTION_COUNT are right.
 */
static int count_right(const struct learning_task *task, struct lstm_model *model, struct batch *batch, struct prng *prng) {
  const struct matrix *input = batch->inputs[0];
  const struct matrix *expected = batch->expected[0];
  int right_count = 0;
  for (int question = 0; question < QUESTION_COUNT; question++) {
    task->write(task, 1, prng, batch->inputs[0], batch->expected[0]);
    struct matrix *output = lstm_model_predict(model, input);
    if (output == NULL) {
      return 0;
    }

    // The answers belong to the last steps.
    int wrong_count = 0;
    for (int answer = 0; answer < expected->rows; answer++) {
      double is_yes = (output->items[input->rows - expected->rows + answer] >= 0.5) ? 1.0 : 0.0;
      wrong_count += (is_yes == expected->items[answer]) ? 0 : 1;
    }
    right_count += (wrong_count == 0) ? 1 : 0;
    matrix_destroy(output);
  }
  return right_count;
}

/**
 * Train a new model with a task, and count what it gets right then.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param uint64_t seed
 *   The seed of the weights and of the sequences.
 *
 * @return int
 *   How many of QUESTION_COUNT new sequences are right, or 0 when something failed.
 */
static int learn_task(const struct learning_task *task, uint64_t seed) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 8, .output_size = 1, .output = LSTM_OUTPUT_YES_NO, .learning_rate = task->learning_rate, .gradient_limit = 1.0};
  struct prng *prng = prng_create(seed);
  struct lstm_model *model = (prng == NULL) ? NULL : lstm_model_create(&options, test_uniform, prng);
  struct batch batch;
  int status = create_batch(task, &batch);
  if (model == NULL) {
    status = 1;
  }
  for (int update = 0; update < task->update_count && status == 0; update++) {
    for (int i = 0; i < BATCH_SIZE; i++) {
      task->write(task, 0, prng, batch.inputs[i], batch.expected[i]);
    }
    status = lstm_model_train(model, batch.inputs, batch.expected, BATCH_SIZE, NULL);
  }
  int right_count = (status == 0) ? count_right(task, model, &batch, prng) : 0;
  free_batch(&batch);
  lstm_model_destroy(model);
  prng_destroy(prng);
  return right_count;
}

/**
 * Check that a model learns a task from each of three seeds.
 *
 * @param const struct learning_task *task
 *   The task.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_task(const struct learning_task *task) {
  int failures = 0;
  for (uint64_t seed = 1; seed <= 3; seed++) {
    int right_count = learn_task(task, seed);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "seed %d: %d of %d new sequences are right", (int)seed, right_count, QUESTION_COUNT);
    failures += unit_test_report(task->name, right_count >= LEAST_RIGHT, name);
  }
  return failures;
}

/** {@inheritdoc} */
int run_lstm_learning_unit_tests(void) {
  // A fifth of the pairs is only for the questions.
  static unsigned char kept_out[PAIR_COUNT];
  struct prng *prng = prng_create(2718);
  if (prng == NULL) {
    return EXIT_FAILURE;
  }
  for (size_t pair = 0; pair < PAIR_COUNT; pair++) {
    uint64_t draw = prng_next_below(prng, KEPT_OUT_EACH);
    kept_out[pair] = (draw == 0) ? 1 : 0;
  }
  prng_destroy(prng);

  const struct learning_task memory = {.name = "remembering a bit for 9 steps", .write = write_memory_sequence, .step_count = MEMORY_STEPS, .answer_count = 1, .learning_rate = 1.0, .update_count = 400, .kept_out = NULL};
  const struct learning_task addition = {.name = "adding two numbers", .write = write_addition_sequence, .step_count = SUM_BITS, .answer_count = SUM_BITS, .learning_rate = 4.0, .update_count = 400, .kept_out = kept_out};
  int failures = check_task(&memory);
  failures += check_task(&addition);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
