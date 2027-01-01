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
 * @file learning_unit_tests.c
 * @brief The tests of whether a model learns: to remember a bit, and to add two numbers.
 */

#include <stdbool.h>
#include <stdint.h>
#include <test.h>
#include "learning_unit_tests.h"
#include "samples.h"

/**
 * How many sequences one update has.
 */
#define BATCH_SIZE 16

/**
 * How many updates a training has.
 */
#define UPDATE_COUNT 400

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
 * The most steps of a sequence, and how many numbers a step has.
 */
#define MOST_STEPS 10
#define INPUT_SIZE 2

/**
 * How many pairs of numbers there are: 256 times 256.
 */
#define PAIR_COUNT 65536

/**
 * Of how many pairs one is kept out of the training.
 */
#define KEPT_OUT_EACH 5

/**
 * A sequence of a task, with its matrices.
 */
struct sequence {

  /**
   * The input.
   *
   * @var double steps[MOST_STEPS * INPUT_SIZE].
   */
  double steps[MOST_STEPS * INPUT_SIZE];

  /**
   * The expected outputs, of which a task uses the first ones.
   *
   * @var double answers[MOST_STEPS].
   */
  double answers[MOST_STEPS];

  /**
   * The input, as a model reads it.
   *
   * @var struct matrix input.
   */
  struct matrix input;

  /**
   * The expected outputs, as a model reads them.
   *
   * @var struct matrix expected.
   */
  struct matrix expected;
};

/**
 * Writes a random sequence of a task.
 *
 * @param const bool *kept_out
 *   For each pair of numbers, whether the training must not see it.
 * @param bool is_question
 *   True for a sequence that the training must not see.
 * @param struct prng *prng
 *   The generator.
 * @param struct sequence *sequence_out
 *   Receives the sequence.
 */
typedef void (*sequence_writer_function)(const bool *kept_out, bool is_question, struct prng *prng, struct sequence *sequence_out);

/**
 * Something to learn: its sequences, and how to train with them.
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
   * The learning rate.
   *
   * @var double learning_rate.
   */
  double learning_rate;
};

/**
 * Write a sequence of the memory task.
 *
 * A step reads a random bit, and a mark that is 1 at the first step only. The answer, at the last
 * step, is the marked bit.
 *
 * @param const bool *kept_out
 *   Not read. There are a thousand sequences, and a model that knows them all has learned the same.
 * @param bool is_question
 *   Not read.
 * @param struct prng *prng
 *   The generator.
 * @param struct sequence *sequence_out
 *   Receives the sequence.
 */
static void write_memory_sequence(const bool *kept_out, bool is_question, struct prng *prng, struct sequence *sequence_out) {
  (void)kept_out;
  (void)is_question;
  for (size_t step = 0; step < MEMORY_STEPS; step++) {
    uint64_t bit = prng_next_below(prng, 2);
    sequence_out->steps[step * INPUT_SIZE] = (double)bit;
    sequence_out->steps[(step * INPUT_SIZE) + 1] = (step == 0) ? 1.0 : 0.0;
  }
  sequence_out->answers[0] = sequence_out->steps[0];
  sequence_out->input = (struct matrix){.items = sequence_out->steps, .row_count = MEMORY_STEPS, .column_count = INPUT_SIZE};
  sequence_out->expected = (struct matrix){.items = sequence_out->answers, .row_count = 1, .column_count = 1};
}

/**
 * Write a sequence of the addition task: two numbers and their sum, one bit a step, the lowest
 * first.
 *
 * @param const bool *kept_out
 *   For each pair of numbers, whether the training must not see it.
 * @param bool is_question
 *   True for a pair that is kept out of the training.
 * @param struct prng *prng
 *   The generator.
 * @param struct sequence *sequence_out
 *   Receives the sequence.
 */
static void write_addition_sequence(const bool *kept_out, bool is_question, struct prng *prng, struct sequence *sequence_out) {
  uint64_t pair = prng_next_below(prng, PAIR_COUNT);
  while (kept_out[pair] != is_question) {
    pair = prng_next_below(prng, PAIR_COUNT);
  }
  uint64_t first = pair >> ADDEND_BITS;
  uint64_t second = pair % (1U << ADDEND_BITS);
  uint64_t sum = first + second;
  for (size_t step = 0; step < SUM_BITS; step++) {
    sequence_out->steps[step * INPUT_SIZE] = (double)((first >> step) % 2);
    sequence_out->steps[(step * INPUT_SIZE) + 1] = (double)((second >> step) % 2);
    sequence_out->answers[step] = (double)((sum >> step) % 2);
  }
  sequence_out->input = (struct matrix){.items = sequence_out->steps, .row_count = SUM_BITS, .column_count = INPUT_SIZE};
  sequence_out->expected = (struct matrix){.items = sequence_out->answers, .row_count = SUM_BITS, .column_count = 1};
}

/**
 * Count the new sequences that a model gets right, each answer of them on the right side of 0.5.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param const bool *kept_out
 *   The pairs of numbers for the questions.
 * @param struct lstm_model *model
 *   The model.
 * @param struct prng *prng
 *   The generator.
 *
 * @return size_t
 *   How many of QUESTION_COUNT are right.
 */
static size_t count_right(const struct learning_task *task, const bool *kept_out, struct lstm_model *model, struct prng *prng) {
  size_t right_count = 0;
  for (size_t question = 0; question < QUESTION_COUNT; question++) {
    struct sequence sequence;
    task->write(kept_out, true, prng, &sequence);
    const struct lstm_example example = {.input = &sequence.input, .expected = &sequence.expected};
    struct lstm_measure measure = {.right_share = 0.0};
    enum lstm_status status = lstm_model_measure(model, &example, 1, &measure);
    right_count += (status == LSTM_OK && measure.right_share == 1.0) ? 1 : 0;
  }
  return right_count;
}

/**
 * Check that a model learns a task from each of three seeds.
 *
 * @param const struct learning_task *task
 *   The task.
 * @param const bool *kept_out
 *   The pairs of numbers that are only for the questions.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_task(const struct learning_task *task, const bool *kept_out) {
  const struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = 8, .output_size = 1, .output = LSTM_OUTPUT_YES_NO, .learning_rate = task->learning_rate, .gradient_limit = 1.0};
  size_t failures = 0;
  for (size_t seed = 1; seed <= 3; seed++) {
    struct prng prng = prng_start(seed);
    struct lstm_model *model = sample_create_model(&options, seed);
    enum lstm_status status = LSTM_OK;
    for (size_t update = 0; update < UPDATE_COUNT && status == LSTM_OK; update++) {
      struct sequence sequences[BATCH_SIZE];
      struct lstm_example examples[BATCH_SIZE];
      for (size_t i = 0; i < BATCH_SIZE; i++) {
        task->write(kept_out, false, &prng, &sequences[i]);
        examples[i] = (struct lstm_example){.input = &sequences[i].input, .expected = &sequences[i].expected};
      }
      status = lstm_model_train(model, examples, BATCH_SIZE, NULL);
    }
    size_t right_count = count_right(task, kept_out, model, &prng);
    unit_test_begin_numbered_case(task->name, seed);
    failures += sample_check_status("the status of the trainings", status, LSTM_OK);
    failures += unit_test_report("the new sequences", "at least 990 of 1,000 are right", right_count >= LEAST_RIGHT);
    unit_test_end_case();
    lstm_model_destroy(&model);
  }
  return failures;
}

/** {@inheritdoc} */
size_t run_learning_unit_tests(void) {
  // A fifth of the pairs is only for the questions.
  static bool kept_out[PAIR_COUNT];
  struct prng prng = prng_start(2718);
  for (size_t pair = 0; pair < PAIR_COUNT; pair++) {
    uint64_t draw = prng_next_below(&prng, KEPT_OUT_EACH);
    kept_out[pair] = (draw == 0);
  }
  static const struct learning_task tasks[] = {
    {.name = "remembering a bit for 9 steps, seed", .write = write_memory_sequence, .learning_rate = 1.0},
    {.name = "adding two numbers, seed", .write = write_addition_sequence, .learning_rate = 4.0},
  };
  size_t failures = check_task(&tasks[0], kept_out);
  return failures + check_task(&tasks[1], kept_out);
}
