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
#define CELL_ARRAYS 5

/**
 * How many arrays the steps have.
 */
#define STEP_ARRAYS 5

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
 * List the arrays of a cell, but for those of its layers and of its steps.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose sizes are set.
 * @param struct allocator_array *arrays_out
 *   Receives CELL_ARRAYS arrays.
 */
static void list_arrays(struct lstm_cell *cell, struct allocator_array *arrays_out) {
  size_t states_size = cell->shape.states_size;
  arrays_out[0] = (struct allocator_array){.doubles = &cell->d_sums, .count = allocator_size_multiply(LSTM_GATE_COUNT, states_size)};
  arrays_out[1] = (struct allocator_array){.doubles = &cell->d_read, .count = allocator_size_add(cell->shape.input_size, states_size)};
  arrays_out[2] = (struct allocator_array){.doubles = &cell->first_cell_state, .count = states_size};
  arrays_out[3] = (struct allocator_array){.doubles = &cell->d_hidden_state, .count = states_size};
  arrays_out[4] = (struct allocator_array){.doubles = &cell->d_cell_state, .count = states_size};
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
  size_t states_count = allocator_size_multiply(steps->capacity, shape->states_size);
  arrays_out[0] = (struct allocator_array){.doubles = &steps->reads, .count = allocator_size_multiply(steps->capacity, read_size)};
  arrays_out[1] = (struct allocator_array){.doubles = &steps->gate_values, .count = allocator_size_multiply(LSTM_GATE_COUNT, states_count)};
  arrays_out[2] = (struct allocator_array){.doubles = &steps->cell_states, .count = states_count};
  arrays_out[3] = (struct allocator_array){.doubles = &steps->hidden_states, .count = states_count};
  arrays_out[4] = (struct allocator_array){.doubles = &steps->d_inputs, .count = allocator_size_multiply(steps->capacity, shape->input_size)};
}

/**
 * Make the layers and the arrays of a cell whose sizes are set.
 *
 * @param struct lstm_cell *cell
 *   The cell. It can be destroyed also after a failure.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
static enum lstm_status create_parts(struct lstm_cell *cell) {
  size_t read_size = allocator_size_add(cell->shape.input_size, cell->shape.states_size);
  size_t sum_count = allocator_size_multiply(LSTM_GATE_COUNT, cell->shape.states_size);
  enum lstm_status layer_status = lstm_internal_layer_create(read_size, sum_count, &cell->gates);
  if (layer_status != LSTM_OK) {
    return layer_status;
  }

  // The weights of the layers are more numbers than each of these arrays has. So no size is too
  // large here.
  struct allocator_array arrays[CELL_ARRAYS];
  list_arrays(cell, arrays);
  return (allocator_create_arrays(arrays, CELL_ARRAYS) == ALLOCATOR_OK) ? LSTM_OK : LSTM_NO_MEMORY;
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
  enum lstm_status status = create_parts(cell);
  if (status != LSTM_OK) {
    lstm_cell_destroy(&cell);
    return status;
  }
  *cell_out = cell;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_cell_draw(const struct lstm_cell *cell, prng_uniform_function uniform, void *context) {
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    const struct lstm_layer layer = lstm_internal_cell_find_gate(cell, gate);
    enum lstm_status status = lstm_internal_layer_draw(&layer, uniform, context);
    if (status != LSTM_OK) {
      return status;
    }
  }
  const struct lstm_layer forget_gate = lstm_internal_cell_find_gate(cell, LSTM_STEP_FORGET_GATE);
  num_fill(FORGET_GATE_BIAS, forget_gate.bias, cell->shape.states_size);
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
 *   The cell. Nobody may use its steps afterwards.
 */
static void free_steps(struct lstm_cell *cell) {
  struct allocator_array arrays[STEP_ARRAYS];
  list_step_arrays(&cell->shape, &cell->steps, arrays);
  allocator_free_arrays(arrays, STEP_ARRAYS);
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
  dense_layer_destroy(&(*cell)->gates);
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
  struct lstm_steps steps = {.capacity = step_count, .reads = NULL};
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
  size_t states_size = cell->shape.states_size;
  if (part == LSTM_STEP_CELL_STATE) {
    return &cell->steps.cell_states[step * states_size];
  }
  if (part == LSTM_STEP_HIDDEN_STATE) {
    return &cell->steps.hidden_states[step * states_size];
  }
  return &cell->steps.gate_values[((step * LSTM_GATE_COUNT) + (size_t)part) * states_size];
}

/** {@inheritdoc} */
struct lstm_layer lstm_internal_cell_find_gate(const struct lstm_cell *cell, size_t gate) {
  size_t states_size = cell->shape.states_size;
  return lstm_internal_layer_find(cell->gates, gate * states_size, states_size);
}

/** {@inheritdoc} */
struct lstm_layer lstm_internal_cell_find_gates(const struct lstm_cell *cell) {
  return lstm_internal_layer_find(cell->gates, 0, LSTM_GATE_COUNT * cell->shape.states_size);
}

/** {@inheritdoc} */
void lstm_internal_cell_clear_gradient(const struct lstm_cell *cell) {
  const struct lstm_layer gates = lstm_internal_cell_find_gates(cell);
  lstm_internal_layer_clear_gradient(&gates);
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
  const struct lstm_cell *cell = context;
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    struct lstm_layer layer = lstm_internal_cell_find_gate(cell, gate);
    struct parameter_part part = parameter_begin_part(collector, gate_names[gate]);
    part.count = lstm_internal_layer_list_parameters(&layer, part.blocks, part.room);
    parameter_end_part(collector, &part);
  }
}

/** {@inheritdoc} */
size_t lstm_cell_list_parameters(struct lstm_cell *cell, struct parameter_block *blocks_out, size_t room) {
  return parameter_fill_list(collect_parameters, cell, blocks_out, room);
}
