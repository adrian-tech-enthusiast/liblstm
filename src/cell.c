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
 * @file cell.c
 * @brief The life of a cell: its parts, its first weights, and its room for the steps of a
 *   sequence.
 */

#include <allocator.h>
#include <allocator_arrays.h>
#include <allocator_size.h>
#include <num.h>
#include "../include/lstm_cell.h"
#include "cell.h"

/**
 * The first bias of the forget gate. The gate starts at sigmoid(1) = 0.73, and the cell remembers
 * before it has learned anything.
 */
#define FORGET_GATE_BIAS 1.0

/**
 * How many arrays a cell has beside those of its layers and of its steps.
 */
#define OWN_ARRAYS (LSTM_GATE_COUNT + 3)

/**
 * How many arrays a cell has beside those of its steps.
 */
#define CELL_ARRAYS ((LSTM_GATE_COUNT * LSTM_LAYER_ARRAYS) + OWN_ARRAYS)

/**
 * How many arrays the steps have.
 */
#define STEP_ARRAYS (LSTM_STEP_PART_COUNT + 2)

/**
 * What the layers are called in the list of the parameters, each at its place of enum
 * lstm_step_part.
 */
static const char *const gate_names[LSTM_GATE_COUNT] = {
  [LSTM_STEP_FORGET_GATE] = "forget gate",
  [LSTM_STEP_INPUT_GATE] = "input gate",
  [LSTM_STEP_CANDIDATE] = "candidate",
  [LSTM_STEP_OUTPUT_GATE] = "output gate",
};

/**
 * List the arrays of a cell, but for those of its steps.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose sizes are set, also those of its layers.
 * @param struct allocator_array *arrays_out
 *   Receives CELL_ARRAYS arrays.
 */
static void list_arrays(struct lstm_cell *cell, struct allocator_array *arrays_out) {
  size_t states_size = cell->shape.states_size;
  struct allocator_array *own = &arrays_out[LSTM_GATE_COUNT * LSTM_LAYER_ARRAYS];
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    lstm_internal_layer_list_arrays(&cell->gates[gate], &arrays_out[gate * LSTM_LAYER_ARRAYS]);
    own[gate] = (struct allocator_array){.doubles = &cell->d_sums[gate], .count = states_size};
  }
  own[LSTM_GATE_COUNT] = (struct allocator_array){.doubles = &cell->first_cell_state, .count = states_size};
  own[LSTM_GATE_COUNT + 1] = (struct allocator_array){.doubles = &cell->d_hidden_state, .count = states_size};
  own[LSTM_GATE_COUNT + 2] = (struct allocator_array){.doubles = &cell->d_cell_state, .count = states_size};
}

/**
 * List the arrays of the steps.
 *
 * @param const struct lstm_cell_shape *shape
 *   The sizes of the cell.
 * @param struct lstm_steps *steps
 *   The steps, whose capacity is set.
 * @param struct allocator_array *arrays_out
 *   Receives STEP_ARRAYS arrays.
 */
static void list_step_arrays(const struct lstm_cell_shape *shape, struct lstm_steps *steps, struct allocator_array *arrays_out) {
  size_t read_size = shape->input_size + shape->states_size;
  for (size_t part = 0; part < LSTM_STEP_PART_COUNT; part++) {
    arrays_out[part] = (struct allocator_array){.doubles = &steps->parts[part], .count = allocator_size_multiply(steps->capacity, shape->states_size)};
  }
  arrays_out[LSTM_STEP_PART_COUNT] = (struct allocator_array){.doubles = &steps->reads, .count = allocator_size_multiply(steps->capacity, read_size)};
  arrays_out[LSTM_STEP_PART_COUNT + 1] = (struct allocator_array){.doubles = &steps->d_inputs, .count = allocator_size_multiply(steps->capacity, shape->input_size)};
}

/**
 * Make the arrays of a cell whose sizes are set.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_TOO_LARGE, or LSTM_NO_MEMORY. Then none of the arrays is there.
 */
static enum lstm_status create_arrays(struct lstm_cell *cell) {
  struct allocator_array arrays[CELL_ARRAYS];
  list_arrays(cell, arrays);
  enum allocator_status status = allocator_create_arrays(arrays, CELL_ARRAYS);
  if (status == ALLOCATOR_TOO_LARGE) {
    return LSTM_TOO_LARGE;
  }
  return (status == ALLOCATOR_OK) ? LSTM_OK : LSTM_NO_MEMORY;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_cell_create_zeros(const struct lstm_cell_shape *shape, struct lstm_cell **cell_out) {
  *cell_out = NULL;
  if (shape == NULL || shape->input_size == 0 || shape->states_size == 0) {
    return LSTM_BAD_ARGUMENT;
  }
  struct lstm_cell *cell = allocator_allocate_zeroed(1, sizeof(*cell));
  if (cell == NULL) {
    return LSTM_NO_MEMORY;
  }
  cell->shape = *shape;
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    cell->gates[gate].input_size = allocator_size_add(shape->input_size, shape->states_size);
    cell->gates[gate].output_size = shape->states_size;
  }
  enum lstm_status status = create_arrays(cell);
  if (status != LSTM_OK) {
    allocator_free(cell);
    return status;
  }
  *cell_out = cell;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_cell_draw(struct lstm_cell *cell, prng_uniform_function uniform, void *context) {
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    enum lstm_status status = lstm_internal_layer_draw(&cell->gates[gate], uniform, context);
    if (status != LSTM_OK) {
      return status;
    }
  }
  num_fill(FORGET_GATE_BIAS, cell->gates[LSTM_STEP_FORGET_GATE].bias, cell->shape.states_size);
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_cell_create(const struct lstm_cell_shape *shape, prng_uniform_function uniform, void *context, struct lstm_cell **cell_out) {
  if (cell_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *cell_out = NULL;
  if (uniform == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = lstm_internal_cell_create_zeros(shape, cell_out);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_cell_draw(*cell_out, uniform, context);
  if (status != LSTM_OK) {
    lstm_cell_destroy(cell_out);
  }
  return status;
}

/**
 * Free the memory for the steps of a cell.
 *
 * @param struct lstm_cell *cell
 *   The cell. It has room for no step afterwards.
 */
static void free_steps(struct lstm_cell *cell) {
  struct allocator_array arrays[STEP_ARRAYS];
  list_step_arrays(&cell->shape, &cell->steps, arrays);
  allocator_free_arrays(arrays, STEP_ARRAYS);
  cell->steps.capacity = 0;
}

/** {@inheritdoc} */
void lstm_cell_destroy(struct lstm_cell **cell) {
  if (cell == NULL || *cell == NULL) {
    return;
  }
  free_steps(*cell);
  struct allocator_array arrays[CELL_ARRAYS];
  list_arrays(*cell, arrays);
  allocator_free_arrays(arrays, CELL_ARRAYS);
  allocator_free(*cell);
  *cell = NULL;
}

/** {@inheritdoc} */
struct lstm_cell_shape lstm_cell_shape(const struct lstm_cell *cell) {
  const struct lstm_cell_shape no_shape = {.input_size = 0, .states_size = 0};
  return (cell == NULL) ? no_shape : cell->shape;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_cell_reserve(struct lstm_cell *cell, size_t step_count) {
  if (step_count <= cell->steps.capacity) {
    return LSTM_OK;
  }

  // The new memory comes first. So a cell without enough memory can still run a short sequence.
  struct lstm_steps steps = {.capacity = step_count, .reads = NULL, .parts = {NULL}, .d_inputs = NULL};
  struct allocator_array arrays[STEP_ARRAYS];
  list_step_arrays(&cell->shape, &steps, arrays);
  if (allocator_create_arrays(arrays, STEP_ARRAYS) != ALLOCATOR_OK) {
    return LSTM_NO_MEMORY;
  }
  free_steps(cell);
  cell->steps = steps;
  return LSTM_OK;
}

/** {@inheritdoc} */
double* lstm_internal_cell_get_part(const struct lstm_cell *cell, enum lstm_step_part part, size_t step) {
  return &cell->steps.parts[part][step * cell->shape.states_size];
}

/** {@inheritdoc} */
void lstm_internal_cell_clear_gradient(const struct lstm_cell *cell) {
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    lstm_internal_layer_clear_gradient(&cell->gates[gate]);
  }
}

/**
 * Add the parameters of a cell to a list, one layer after the other.
 *
 * @param struct parameter_collector *collector
 *   The list.
 * @param void *context
 *   The cell.
 */
static void collect_parameters(struct parameter_collector *collector, void *context) {
  struct lstm_cell *cell = context;
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    struct parameter_part part = parameter_begin_part(collector, gate_names[gate]);
    part.count = lstm_internal_layer_list_parameters(&cell->gates[gate], part.blocks, part.room);
    parameter_end_part(collector, &part);
  }
}

/** {@inheritdoc} */
size_t lstm_cell_list_parameters(struct lstm_cell *cell, struct parameter_block *blocks_out, size_t room) {
  return parameter_fill_list(collect_parameters, cell, blocks_out, room);
}
