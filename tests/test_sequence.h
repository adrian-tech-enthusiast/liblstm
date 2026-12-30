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
 * @file test_sequence.h
 * @brief What several test files need: cells, sequences and weights that are easy to compare.
 */

#ifndef TEST_SEQUENCE_H
#define TEST_SEQUENCE_H

#include <stdint.h>
#include <prng.h>
#include "../include/lstm.h"

/**
 * A sequence for a cell: an input for each step, and an expected output or NULL.
 */
struct test_sequence {

  /**
   * The input of each step.
   *
   * @var struct vector **inputs.
   */
  struct vector **inputs;

  /**
   * The expected output of each step, NULL where there is none.
   *
   * @var struct vector **outputs.
   */
  struct vector **outputs;

  /**
   * How many steps there are.
   *
   * @var int step_count.
   */
  int step_count;
};

/**
 * Create a sequence of random numbers that fits a cell. An expected number is between -1 and 1, a
 * yes or no is 1 or 0, and a class is drawn evenly.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param int step_count
 *   How many steps the sequence has.
 * @param int first_answer
 *   The first step with an expected output, counted from 0. The steps before it have none.
 * @param struct prng *prng
 *   The generator.
 *
 * @return struct test_sequence*
 *   The sequence, which test_sequence_destroy() frees; otherwise NULL.
 */
struct test_sequence* test_sequence_create(const struct lstm_cell *cell, int step_count, int first_answer, struct prng *prng);

/**
 * Create a sequence from tables.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param int step_count
 *   How many steps the sequence has.
 * @param int first_answer
 *   The first step with an expected output, counted from 0.
 * @param const double *inputs
 *   The inputs, input_size numbers for each step.
 * @param const double *outputs
 *   The expected outputs, output_size numbers for each step, also for the steps without an answer.
 *
 * @return struct test_sequence*
 *   The sequence, which test_sequence_destroy() frees; otherwise NULL.
 */
struct test_sequence* test_sequence_from_tables(const struct lstm_cell *cell, int step_count, int first_answer, const double *inputs, const double *outputs);

/**
 * Put the vectors of some steps into a matrix, a row for each.
 *
 * @param struct vector *const *rows
 *   The vectors, all of the same size.
 * @param int first
 *   The first one to take, counted from 0.
 * @param int end
 *   The one after the last to take.
 *
 * @return struct matrix*
 *   The matrix, which matrix_destroy() frees; otherwise NULL.
 */
struct matrix* test_matrix_from_vectors(struct vector *const *rows, int first, int end);

/**
 * Free a sequence.
 *
 * @param struct test_sequence *sequence
 *   The sequence, or NULL to do nothing.
 */
void test_sequence_destroy(struct test_sequence *sequence);

/**
 * Draw a number for lstm_cell_create() from a generator of libprng.
 *
 * @param void *state
 *   The generator, a struct prng.
 *
 * @return double
 *   A number in [0, 1).
 */
double test_uniform(void *state);

/**
 * A generator that needs no memory, for a test that counts what the library asks for. It also knows
 * how many numbers it gave.
 */
struct test_generator {

  /**
   * What decides the numbers.
   *
   * @var uint64_t seed.
   */
  uint64_t seed;

  /**
   * How many numbers it gave.
   *
   * @var uint64_t given_count.
   */
  uint64_t given_count;
};

/**
 * Draw a number for lstm_cell_create() from a struct test_generator.
 *
 * @param void *state
 *   The generator.
 *
 * @return double
 *   A number in [0, 1).
 */
double test_generator_next(void *state);

/**
 * Compare the options of a model with others.
 *
 * @param const struct lstm_model *model
 *   The model, or NULL.
 * @param const struct lstm_model_options *expected
 *   The others.
 *
 * @return int
 *   1 when all are the same; otherwise 0, also for no model.
 */
int test_model_has_options(const struct lstm_model *model, const struct lstm_model_options *expected);

/**
 * Compare the weights and biases of two cells of the same sizes, bit for bit.
 *
 * @param const struct lstm_cell_trainable_params *first
 *   The parameters of the first one.
 * @param const struct lstm_cell_trainable_params *second
 *   The parameters of the second one.
 *
 * @return int
 *   1 when they are the same; otherwise 0.
 */
int test_params_are_same(const struct lstm_cell_trainable_params *first, const struct lstm_cell_trainable_params *second);

#endif // TEST_SEQUENCE_H
