#include <math.h>
#include <allocator.h>
#include "lstm_cell_trainable_params.h"

/**
 * The forget gate's bias in a new cell: the gate starts at sigmoid(1) = 0.73, and the cell remembers
 * before it has learned anything.
 */
#define FORGET_GATE_BIAS 1.0

/**
 * Tell whether one of the weights or biases is missing.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The parameters.
 *
 * @return int
 *   1 when one of them is NULL; otherwise 0.
 */
static int has_null_block(const struct lstm_cell_trainable_params *params) {
  if (params->w_f == NULL || params->b_f == NULL || params->w_i == NULL || params->b_i == NULL || params->w_c == NULL || params->b_c == NULL || params->w_o == NULL || params->b_o == NULL || params->w_y == NULL || params->b_y == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create_zeros(const struct lstm_cell *cell) {
  struct lstm_cell_trainable_params *params = allocator_allocate(1, sizeof *params);
  if (params == NULL) {
    return NULL;
  }

  // Each gate reads the input and the hidden state. A new matrix and a new vector hold zeros.
  int gate_columns = cell->input_size + cell->states_size;
  params->w_f = matrix_create(cell->states_size, gate_columns);
  params->b_f = vector_create(cell->states_size);
  params->w_i = matrix_create(cell->states_size, gate_columns);
  params->b_i = vector_create(cell->states_size);
  params->w_c = matrix_create(cell->states_size, gate_columns);
  params->b_c = vector_create(cell->states_size);
  params->w_o = matrix_create(cell->states_size, gate_columns);
  params->b_o = vector_create(cell->states_size);

  // The output reads the hidden state only.
  params->w_y = matrix_create(cell->output_size, cell->states_size);
  params->b_y = vector_create(cell->output_size);
  if (has_null_block(params) != 0) {
    lstm_cell_trainable_params_destroy(params);
    return NULL;
  }
  return params;
}

/**
 * Draw a matrix's weights evenly between -r and r, with r = sqrt(6 / (inputs + outputs)).
 *
 * The inputs are its columns, and the outputs its rows.
 *
 * @param struct matrix *weights
 *   The matrix.
 * @param vector_uniform_function uniform
 *   The caller's generator.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return int
 *   0 on success; otherwise 1, when the generator is NULL.
 */
static int draw_weights(struct matrix *weights, vector_uniform_function uniform, void *state) {
  double neighbour_count = (double)weights->columns + (double)weights->rows;
  double limit = sqrt(6.0 / neighbour_count);
  return matrix_fill_random(weights, -limit, limit, uniform, state);
}

/** {@inheritdoc} */
int lstm_cell_trainable_params_start(struct lstm_cell_trainable_params *params, vector_uniform_function uniform, void *state) {
  // The weights, in the order of the struct, so that the same generator gives the same cell.
  int status = draw_weights(params->w_f, uniform, state);
  status += draw_weights(params->w_i, uniform, state);
  status += draw_weights(params->w_c, uniform, state);
  status += draw_weights(params->w_o, uniform, state);
  status += draw_weights(params->w_y, uniform, state);

  // The forget gate starts open. The other biases stay at zero.
  status += vector_fill(params->b_f, FORGET_GATE_BIAS);
  return (status == 0) ? 0 : 1;
}

/** {@inheritdoc} */
struct lstm_cell_params_block lstm_cell_trainable_params_block(const struct lstm_cell_trainable_params *params, int index) {
  const struct matrix *matrices[] = {params->w_f, params->w_i, params->w_c, params->w_o, params->w_y};
  const struct vector *biases[] = {params->b_f, params->b_i, params->b_c, params->b_o, params->b_y};
  int pair = index / 2;

  // An even index is a matrix, and the odd one after it its bias.
  if (index % 2 == 0) {
    const struct matrix *matrix = matrices[pair];
    size_t count = (size_t)matrix->rows * (size_t)matrix->columns;
    struct lstm_cell_params_block weights = {.values = matrix->items, .count = count};
    return weights;
  }
  struct lstm_cell_params_block bias = {.values = biases[pair]->items, .count = (size_t)biases[pair]->capacity};
  return bias;
}

/** {@inheritdoc} */
void lstm_cell_trainable_params_clear(struct lstm_cell_trainable_params *params) {
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    struct lstm_cell_params_block block = lstm_cell_trainable_params_block(params, index);
    for (size_t i = 0; i < block.count; i++) {
      block.values[i] = 0.0;
    }
  }
}

/** {@inheritdoc} */
void lstm_cell_trainable_params_destroy(struct lstm_cell_trainable_params *params) {
  if (params == NULL) {
    return;
  }

  // Both functions do nothing for NULL.
  matrix_destroy(params->w_f);
  vector_destroy(params->b_f);
  matrix_destroy(params->w_i);
  vector_destroy(params->b_i);
  matrix_destroy(params->w_c);
  vector_destroy(params->b_c);
  matrix_destroy(params->w_o);
  vector_destroy(params->b_o);
  matrix_destroy(params->w_y);
  vector_destroy(params->b_y);
  allocator_free(params);
}
