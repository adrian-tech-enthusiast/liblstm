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
 * @file test_sequence.c
 * @brief What several test files need: cells, sequences and weights that are easy to compare.
 */

#include <stdint.h>
#include <string.h>
#include <allocator.h>
#include "../src/lstm_cell_parameters.h"
#include "test_sequence.h"

/** {@inheritdoc} */
void test_sequence_destroy(struct test_sequence *sequence) {
  if (sequence == NULL) {
    return;
  }
  for (int i = 0; i < sequence->step_count; i++) {
    vector_destroy(sequence->inputs[i]);
    vector_destroy(sequence->outputs[i]);
  }
  allocator_free(sequence->inputs);
  allocator_free(sequence->outputs);
  allocator_free(sequence);
}

/**
 * Create a sequence whose numbers are all 0.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param int step_count
 *   How many steps the sequence has.
 * @param int first_answer
 *   The first step with an expected output.
 *
 * @return struct test_sequence*
 *   The sequence; otherwise NULL.
 */
static struct test_sequence* create_zeros(const struct lstm_cell *cell, int step_count, int first_answer) {
  struct test_sequence *sequence = allocator_allocate(1, sizeof(*sequence));
  if (sequence == NULL) {
    return NULL;
  }
  sequence->step_count = 0;
  sequence->inputs = allocator_allocate((size_t)step_count, sizeof(*sequence->inputs));
  sequence->outputs = allocator_allocate((size_t)step_count, sizeof(*sequence->outputs));
  if (sequence->inputs == NULL || sequence->outputs == NULL) {
    test_sequence_destroy(sequence);
    return NULL;
  }

  // step_count counts the steps that exist, so that a failure frees just these.
  int is_missing = 0;
  for (int i = 0; i < step_count; i++) {
    sequence->inputs[i] = vector_create(cell->input_size);
    sequence->outputs[i] = (i >= first_answer) ? vector_create(cell->output_size) : NULL;
    sequence->step_count++;
    if (sequence->inputs[i] == NULL || (i >= first_answer && sequence->outputs[i] == NULL)) {
      is_missing = 1;
    }
  }
  if (is_missing != 0) {
    test_sequence_destroy(sequence);
    return NULL;
  }
  return sequence;
}

/**
 * Fill an expected output with random numbers of its kind.
 *
 * @param enum lstm_output kind
 *   The kind.
 * @param struct vector *output
 *   The output, whose numbers are 0.
 * @param struct prng *prng
 *   The generator.
 */
static void draw_output(enum lstm_output kind, struct vector *output, struct prng *prng) {
  if (kind == LSTM_OUTPUT_CLASS) {
    uint64_t class = prng_next_below(prng, (uint64_t)output->count);
    output->items[class] = 1.0;
    return;
  }
  for (int i = 0; i < output->count; i++) {
    double drawn = prng_next_double(prng);
    if (kind == LSTM_OUTPUT_YES_NO) {
      output->items[i] = (drawn < 0.5) ? 0.0 : 1.0;
    } else {
      output->items[i] = (2.0 * drawn) - 1.0;
    }
  }
}

/** {@inheritdoc} */
struct test_sequence* test_sequence_create(const struct lstm_cell *cell, int step_count, int first_answer, struct prng *prng) {
  struct test_sequence *sequence = create_zeros(cell, step_count, first_answer);
  if (sequence == NULL) {
    return NULL;
  }
  for (int i = 0; i < step_count; i++) {
    for (int k = 0; k < cell->input_size; k++) {
      double drawn = prng_next_double(prng);
      sequence->inputs[i]->items[k] = (2.0 * drawn) - 1.0;
    }
    if (sequence->outputs[i] != NULL) {
      draw_output(cell->output_kind, sequence->outputs[i], prng);
    }
  }
  return sequence;
}

/** {@inheritdoc} */
struct test_sequence* test_sequence_from_tables(const struct lstm_cell *cell, int step_count, int first_answer, const double *inputs, const double *outputs) {
  struct test_sequence *sequence = create_zeros(cell, step_count, first_answer);
  if (sequence == NULL) {
    return NULL;
  }
  for (int i = 0; i < step_count; i++) {
    for (int k = 0; k < cell->input_size; k++) {
      sequence->inputs[i]->items[k] = inputs[(i * cell->input_size) + k];
    }
    for (int k = 0; k < cell->output_size && i >= first_answer; k++) {
      sequence->outputs[i]->items[k] = outputs[(i * cell->output_size) + k];
    }
  }
  return sequence;
}

/** {@inheritdoc} */
struct matrix* test_matrix_from_vectors(struct vector *const *rows, int first, int end) {
  int columns = rows[first]->count;
  struct matrix *matrix = matrix_create(end - first, columns);
  if (matrix == NULL) {
    return NULL;
  }
  for (int row = first; row < end; row++) {
    for (int column = 0; column < columns; column++) {
      (void)matrix_set(matrix, row - first, column, rows[row]->items[column]);
    }
  }
  return matrix;
}

/** {@inheritdoc} */
double test_uniform(void *state) {
  return prng_next_double(state);
}

/** {@inheritdoc} */
double test_generator_next(void *state) {
  struct test_generator *generator = state;
  uint64_t drawn = prng_child_seed(generator->seed, generator->given_count);
  generator->given_count++;

  // Its upper 53 bits, as many as a double has.
  return (double)(drawn >> 11) * 0x1.0p-53;
}

/** {@inheritdoc} */
int test_model_has_options(const struct lstm_model *model, const struct lstm_model_options *expected) {
  if (model == NULL) {
    return 0;
  }
  const struct lstm_model_options options = lstm_model_get_options(model);
  if (options.input_size != expected->input_size || options.states_size != expected->states_size || options.output_size != expected->output_size) {
    return 0;
  }
  return options.output == expected->output && options.learning_rate == expected->learning_rate && options.gradient_limit == expected->gradient_limit;
}

/** {@inheritdoc} */
int test_params_are_same(const struct lstm_cell_trainable_params *first, const struct lstm_cell_trainable_params *second) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list first_block = lstm_internal_parameters_list(first, index);
    struct lstm_number_list second_block = lstm_internal_parameters_list(second, index);
    if (first_block.count != second_block.count) {
      return 0;
    }
    if (memcmp(first_block.values, second_block.values, first_block.count * sizeof(double)) != 0) {
      return 0;
    }
  }
  return 1;
}
