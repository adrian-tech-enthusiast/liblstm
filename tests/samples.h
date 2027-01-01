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
 * @file samples.h
 * @brief What several groups of tests need: models and pairs with known weights, and a way to look
 *   at all of their numbers.
 */

#ifndef SAMPLES_H
#define SAMPLES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <matrixmath.h>
#include <parameter.h>
#include <prng.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"

/**
 * The most numbers that a model or a pair of the tests has.
 */
#define SAMPLE_MOST_NUMBERS 200

/**
 * The most blocks that a model or a pair has.
 */
#define SAMPLE_MOST_BLOCKS 18

/**
 * The loss of a test that no refusal may change.
 */
#define SAMPLE_UNTOUCHED 123.0

/**
 * All numbers of a cell, a model or a pair, one block after the other.
 */
struct sample_numbers {

  /**
   * The numbers.
   *
   * @var double items[SAMPLE_MOST_NUMBERS].
   */
  double items[SAMPLE_MOST_NUMBERS];

  /**
   * How many there are.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Create a cell whose weights come from a seed.
 *
 * @param const struct lstm_cell_shape *shape
 *   Its sizes.
 * @param uint64_t seed
 *   The seed.
 *
 * @return struct lstm_cell*
 *   The cell, or NULL.
 */
struct lstm_cell* sample_create_cell(const struct lstm_cell_shape *shape, uint64_t seed);

/**
 * Create a model whose weights come from a seed.
 *
 * @param const struct lstm_model_options *options
 *   Its options.
 * @param uint64_t seed
 *   The seed.
 *
 * @return struct lstm_model*
 *   The model, or NULL.
 */
struct lstm_model* sample_create_model(const struct lstm_model_options *options, uint64_t seed);

/**
 * Create a pair whose weights come from a seed.
 *
 * @param const struct lstm_pair_options *options
 *   Its options.
 * @param uint64_t seed
 *   The seed.
 *
 * @return struct lstm_pair*
 *   The pair, or NULL.
 */
struct lstm_pair* sample_create_pair(const struct lstm_pair_options *options, uint64_t seed);

/**
 * Take all weights and biases of a model.
 *
 * @param struct lstm_model *model
 *   The model.
 *
 * @return struct sample_numbers
 *   A copy of them.
 */
struct sample_numbers sample_model_weights(struct lstm_model *model);

/**
 * Take the whole gradient of a model.
 *
 * @param struct lstm_model *model
 *   The model.
 *
 * @return struct sample_numbers
 *   A copy of it.
 */
struct sample_numbers sample_model_gradient(struct lstm_model *model);

/**
 * Take all weights and biases of a pair.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 *
 * @return struct sample_numbers
 *   A copy of them.
 */
struct sample_numbers sample_pair_weights(struct lstm_pair *pair);

/**
 * Take the whole gradient of a pair.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 *
 * @return struct sample_numbers
 *   A copy of it.
 */
struct sample_numbers sample_pair_gradient(struct lstm_pair *pair);

/**
 * Tell whether two lists have the same numbers, bit for bit.
 *
 * @param const struct sample_numbers *first
 *   The one list.
 * @param const struct sample_numbers *second
 *   The other one.
 *
 * @return bool
 *   True when they do, and aren't empty.
 */
bool sample_are_same(const struct sample_numbers *first, const struct sample_numbers *second);

/**
 * Give a model other weights and biases.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param const double *numbers
 *   As many numbers as it has, one block after the other. NULL makes them all 0.
 */
void sample_set_model(struct lstm_model *model, const double *numbers);

/**
 * Give a pair other weights and biases.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const double *numbers
 *   As many numbers as it has, one block after the other. NULL makes them all 0.
 */
void sample_set_pair(struct lstm_pair *pair, const double *numbers);

/**
 * Find a block of a model by its name.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param const char *name
 *   The name, such as "output, bias".
 *
 * @return struct parameter_block
 *   The block. Without such a name, a test of its values stops the program.
 */
struct parameter_block sample_model_block(struct lstm_model *model, const char *name);

/**
 * Find a block of a pair by its name.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const char *name
 *   The name, such as "encoder, candidate, bias".
 *
 * @return struct parameter_block
 *   The block. Without such a name, a test of its values stops the program.
 */
struct parameter_block sample_pair_block(struct lstm_pair *pair, const char *name);

/**
 * Draw the steps of a sequence between -1 and 1.
 *
 * @param struct prng *prng
 *   The generator.
 * @param size_t step_count
 *   How many steps.
 * @param size_t column_count
 *   How many numbers each has.
 *
 * @return struct matrix*
 *   The sequence, or NULL.
 */
struct matrix* sample_draw_steps(struct prng *prng, size_t step_count, size_t column_count);

/**
 * Draw the right answers to some steps: numbers between -1 and 1, yes or no, or one class.
 *
 * @param struct prng *prng
 *   The generator.
 * @param enum lstm_output output
 *   The kind.
 * @param size_t step_count
 *   How many steps.
 * @param size_t column_count
 *   How many numbers each has.
 *
 * @return struct matrix*
 *   The answers, or NULL.
 */
struct matrix* sample_draw_answers(struct prng *prng, enum lstm_output output, size_t step_count, size_t column_count);

/**
 * Compare a status with the expected one. A line of a failure shows the sentences of both.
 *
 * @param const char *name
 *   Which check it is, without a full stop.
 * @param enum lstm_status actual
 *   The status.
 * @param enum lstm_status expected
 *   The status that is expected.
 *
 * @return size_t
 *   0 when both are the same, otherwise 1.
 */
size_t sample_check_status(const char *name, enum lstm_status actual, enum lstm_status expected);

/**
 * Begin a case whose name has two parts, such as "a model: no input". libtest has one name at a
 * time, and the lines of two cases must not be the same. unit_test_end_case() ends it.
 *
 * @param const char *group
 *   The first part.
 * @param const char *name
 *   The second one.
 */
void sample_begin_case(const char *group, const char *name);

#endif // SAMPLES_H
