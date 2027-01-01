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
 * @file samples.c
 * @brief What several groups of tests need: models and pairs with known weights, and a way to look
 *   at all of their numbers.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <num.h>
#include <test.h>
#include "samples.h"

/** {@inheritdoc} */
struct lstm_cell* sample_create_cell(const struct lstm_cell_shape *shape, uint64_t seed) {
  struct prng prng = prng_start(seed);
  struct lstm_cell *cell = NULL;
  enum lstm_status status = lstm_cell_create(shape, prng_uniform, &prng, &cell);
  return (status == LSTM_OK) ? cell : NULL;
}

/** {@inheritdoc} */
struct lstm_model* sample_create_model(const struct lstm_model_options *options, uint64_t seed) {
  struct prng prng = prng_start(seed);
  struct lstm_model *model = NULL;
  enum lstm_status status = lstm_model_create(options, prng_uniform, &prng, &model);
  return (status == LSTM_OK) ? model : NULL;
}

/** {@inheritdoc} */
struct lstm_pair* sample_create_pair(const struct lstm_pair_options *options, uint64_t seed) {
  struct prng prng = prng_start(seed);
  struct lstm_pair *pair = NULL;
  enum lstm_status status = lstm_pair_create(options, prng_uniform, &prng, &pair);
  return (status == LSTM_OK) ? pair : NULL;
}

/**
 * Put the values or the gradients of some blocks into one list.
 *
 * @param const struct parameter_block *blocks
 *   The blocks.
 * @param size_t block_count
 *   How many there are.
 * @param bool is_gradient
 *   True for the gradients.
 *
 * @return struct sample_numbers
 *   A copy of them.
 */
static struct sample_numbers copy_blocks(const struct parameter_block *blocks, size_t block_count, bool is_gradient) {
  struct sample_numbers numbers = {.count = 0};
  for (size_t i = 0; i < block_count; i++) {
    const double *source = is_gradient ? blocks[i].gradient : blocks[i].values;
    for (size_t j = 0; j < blocks[i].count && numbers.count < SAMPLE_MOST_NUMBERS; j++) {
      numbers.items[numbers.count] = source[j];
      numbers.count++;
    }
  }
  return numbers;
}

/** {@inheritdoc} */
struct sample_numbers sample_model_weights(struct lstm_model *model) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, SAMPLE_MOST_BLOCKS);
  return copy_blocks(blocks, block_count, false);
}

/** {@inheritdoc} */
struct sample_numbers sample_model_gradient(struct lstm_model *model) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, SAMPLE_MOST_BLOCKS);
  return copy_blocks(blocks, block_count, true);
}

/** {@inheritdoc} */
struct sample_numbers sample_pair_weights(struct lstm_pair *pair) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, SAMPLE_MOST_BLOCKS);
  return copy_blocks(blocks, block_count, false);
}

/** {@inheritdoc} */
struct sample_numbers sample_pair_gradient(struct lstm_pair *pair) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, SAMPLE_MOST_BLOCKS);
  return copy_blocks(blocks, block_count, true);
}

/** {@inheritdoc} */
bool sample_are_same(const struct sample_numbers *first, const struct sample_numbers *second) {
  return first->count > 0 && first->count == second->count && unit_test_are_same_numbers(first->items, second->items, first->count);
}

/**
 * Write numbers into some blocks, one after the other.
 *
 * @param const struct parameter_block *blocks
 *   The blocks, whose values are written.
 * @param size_t block_count
 *   How many there are.
 * @param const double *numbers
 *   The numbers, or NULL for zeros.
 */
static void set_blocks(const struct parameter_block *blocks, size_t block_count, const double *numbers) {
  size_t first = 0;
  for (size_t i = 0; i < block_count; i++) {
    if (numbers == NULL) {
      num_clear(blocks[i].values, blocks[i].count);
    } else {
      num_copy(&numbers[first], blocks[i].values, blocks[i].count);
    }
    first += blocks[i].count;
  }
}

/** {@inheritdoc} */
void sample_set_model(struct lstm_model *model, const double *numbers) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, SAMPLE_MOST_BLOCKS);
  set_blocks(blocks, block_count, numbers);
}

/** {@inheritdoc} */
void sample_set_pair(struct lstm_pair *pair, const double *numbers) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, SAMPLE_MOST_BLOCKS);
  set_blocks(blocks, block_count, numbers);
}

/**
 * Find a block by its name.
 *
 * @param const struct parameter_block *blocks
 *   The blocks.
 * @param size_t block_count
 *   How many there are.
 * @param const char *name
 *   The name.
 *
 * @return struct parameter_block
 *   The block, or an empty one.
 */
static struct parameter_block find_block(const struct parameter_block *blocks, size_t block_count, const char *name) {
  for (size_t i = 0; i < block_count; i++) {
    if (strcmp(blocks[i].name, name) == 0) {
      return blocks[i];
    }
  }
  const struct parameter_block no_block = {.name = ""};
  return no_block;
}

/** {@inheritdoc} */
struct parameter_block sample_model_block(struct lstm_model *model, const char *name) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, SAMPLE_MOST_BLOCKS);
  return find_block(blocks, block_count, name);
}

/** {@inheritdoc} */
struct parameter_block sample_pair_block(struct lstm_pair *pair, const char *name) {
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, SAMPLE_MOST_BLOCKS);
  return find_block(blocks, block_count, name);
}

/** {@inheritdoc} */
struct matrix* sample_draw_steps(struct prng *prng, size_t step_count, size_t column_count) {
  struct matrix *steps = matrix_create(step_count, column_count);
  for (size_t i = 0; steps != NULL && i < step_count * column_count; i++) {
    double drawn = prng_next_double(prng);
    steps->items[i] = (2.0 * drawn) - 1.0;
  }
  return steps;
}

/** {@inheritdoc} */
struct matrix* sample_draw_answers(struct prng *prng, enum lstm_output output, size_t step_count, size_t column_count) {
  if (output == LSTM_OUTPUT_NUMBER) {
    return sample_draw_steps(prng, step_count, column_count);
  }
  struct matrix *answers = matrix_create(step_count, column_count);
  for (size_t step = 0; answers != NULL && step < step_count; step++) {
    double *row = matrix_get_row(answers, step);
    if (output == LSTM_OUTPUT_CLASS) {
      uint64_t class = prng_next_below(prng, column_count);
      row[class] = 1.0;
      continue;
    }
    for (size_t i = 0; i < column_count; i++) {
      double drawn = prng_next_double(prng);
      row[i] = (drawn < 0.5) ? 0.0 : 1.0;
    }
  }
  return answers;
}

/** {@inheritdoc} */
size_t sample_check_status(const char *name, enum lstm_status actual, enum lstm_status expected) {
  const char *actual_text = lstm_status_text(actual);
  const char *expected_text = lstm_status_text(expected);
  return unit_test_text(name, actual_text, expected_text);
}

/** {@inheritdoc} */
void sample_begin_case(const char *group, const char *name) {
  static char whole_name[256];
  (void)snprintf(whole_name, sizeof(whole_name), "%s: %s", group, name); // Every name of the tests fits.
  unit_test_begin_case(whole_name);
}
