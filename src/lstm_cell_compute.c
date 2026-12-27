#include <activation.h>
#include <allocator.h>
#include "lstm_cell_compute.h"
#include "lstm_output.h"

/**
 * Tell whether one of a workspace's vectors is missing.
 *
 * @param const struct lstm_cell_workspace *workspace
 *   The workspace.
 *
 * @return int
 *   1 when one of them is NULL; otherwise 0.
 */
static int has_null_vector(const struct lstm_cell_workspace *workspace) {
  if (workspace->d_h == NULL || workspace->d_c == NULL || workspace->d_y == NULL || workspace->d_f == NULL || workspace->d_i == NULL || workspace->d_g == NULL || workspace->d_o == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_cell_workspace *lstm_internal_workspace_create(const struct lstm_cell *cell) {
  struct lstm_cell_workspace *workspace = allocator_allocate(1, sizeof *workspace);
  if (workspace == NULL) {
    return NULL;
  }
  workspace->d_h = vector_create(cell->states_size);
  workspace->d_c = vector_create(cell->states_size);
  workspace->d_y = vector_create(cell->output_size);
  workspace->d_f = vector_create(cell->states_size);
  workspace->d_i = vector_create(cell->states_size);
  workspace->d_g = vector_create(cell->states_size);
  workspace->d_o = vector_create(cell->states_size);
  if (has_null_vector(workspace) != 0) {
    lstm_internal_workspace_destroy(workspace);
    return NULL;
  }
  return workspace;
}

/** {@inheritdoc} */
void lstm_internal_workspace_destroy(struct lstm_cell_workspace *workspace) {
  if (workspace == NULL) {
    return;
  }

  // vector_destroy() does nothing for NULL.
  vector_destroy(workspace->d_h);
  vector_destroy(workspace->d_c);
  vector_destroy(workspace->d_y);
  vector_destroy(workspace->d_f);
  vector_destroy(workspace->d_i);
  vector_destroy(workspace->d_g);
  vector_destroy(workspace->d_o);
  allocator_free(workspace);
}

/**
 * Compute activation(W * x + b).
 *
 * @param const struct matrix *w
 *   The weights: W.
 * @param const struct vector *x
 *   What they are multiplied with, a number for each column.
 * @param const struct vector *b
 *   The bias, a number for each row.
 * @param vector_walk_function activation
 *   The activation function.
 * @param struct vector *result
 *   Where the result is written, a number for each row.
 */
static void compute_dense(const struct matrix *w, const struct vector *x, const struct vector *b, vector_walk_function activation, struct vector *result) {
  // The compiler can do several numbers at once when the ends and the addresses can't change in the loop.
  const int columns = w->columns;
  const double *values = x->items;
  for (int row = 0; row < w->rows; row++) {
    const double *weights = &w->items[(size_t)row * (size_t)columns];
    double sum = 0.0;
    for (int column = 0; column < columns; column++) {
      sum += weights[column] * values[column];
    }
    result->items[row] = activation(sum + b->items[row]);
  }
}

/** {@inheritdoc} */
void lstm_internal_cell_compute_step(const struct lstm_cell *cell, struct lstm_cell_timestamp *step) {
  // The four gates read the same x.
  const struct lstm_cell_trainable_params *params = cell->params;
  compute_dense(params->w_f, step->cache_x, params->b_f, isigmoid, step->cache_f);
  compute_dense(params->w_i, step->cache_x, params->b_i, isigmoid, step->cache_i);
  compute_dense(params->w_c, step->cache_x, params->b_c, itanh, step->cache_c);
  compute_dense(params->w_o, step->cache_x, params->b_o, isigmoid, step->cache_o);

  // The two states: c = f * (the c before) + i * g, and h = o * tanh(c).
  for (int j = 0; j < cell->states_size; j++) {
    double kept = step->cache_f->items[j] * step->in_c->items[j];
    double added = step->cache_i->items[j] * step->cache_c->items[j];
    double state = kept + added;
    step->out_c->items[j] = state;
    step->out_h->items[j] = step->cache_o->items[j] * itanh(state);
  }

  // The output: Wy * h + by, and what the kind of output makes of it.
  compute_dense(params->w_y, step->out_h, params->b_y, identity, step->raw_output);
  lstm_internal_output_show(cell->output_kind, step->raw_output, step->output);
}

/**
 * Add d * x' to a matrix, and d to its bias: the gradient of a dense layer whose sum has the gradient d.
 *
 * @param const struct vector *d
 *   The gradient by the sum, a number for each row.
 * @param const struct vector *x
 *   What the layer read, a number for each column.
 * @param struct matrix *d_w
 *   The gradient by the weights.
 * @param struct vector *d_b
 *   The gradient by the bias.
 */
static void add_dense_gradient(const struct vector *d, const struct vector *x, struct matrix *d_w, struct vector *d_b) {
  const int columns = d_w->columns;
  const double *values = x->items;
  for (int row = 0; row < d_w->rows; row++) {
    double *row_gradient = &d_w->items[(size_t)row * (size_t)columns];
    double by_sum = d->items[row];
    for (int column = 0; column < columns; column++) {
      row_gradient[column] += by_sum * values[column];
    }
    d_b->items[row] += by_sum;
  }
}

/**
 * Add W' * d to the gradient by what a dense layer read, for the last columns of W only.
 *
 * @param const struct matrix *w
 *   The weights: W.
 * @param const struct vector *d
 *   The gradient by the layer's sum, a number for each row.
 * @param struct vector *d_x
 *   The gradient that it is added to. Its numbers belong to the last columns, as many as it has. A gate
 *   reads the input first, whose gradient nobody needs.
 */
static void add_input_gradient(const struct matrix *w, const struct vector *d, struct vector *d_x) {
  const int count = d_x->capacity;
  int first_column = w->columns - count;
  double *gradient = d_x->items;
  for (int row = 0; row < w->rows; row++) {
    const double *weights = &w->items[((size_t)row * (size_t)w->columns) + (size_t)first_column];
    double by_sum = d->items[row];
    for (int column = 0; column < count; column++) {
      gradient[column] += weights[column] * by_sum;
    }
  }
}

/**
 * Compute the gradients by the sums of the four gates, and the one by the cell state before the step.
 *
 * @param const struct lstm_cell_timestamp *step
 *   The step.
 * @param struct lstm_cell_workspace *workspace
 *   The workspace. Its d_h is h_ of the formulas, and its d_c the gradient by the cell state after the
 *   step, which becomes the one before it.
 */
static void compute_gate_gradients(const struct lstm_cell_timestamp *step, struct lstm_cell_workspace *workspace) {
  for (int j = 0; j < step->out_c->capacity; j++) {
    double f = step->cache_f->items[j];
    double i = step->cache_i->items[j];
    double g = step->cache_c->items[j];
    double o = step->cache_o->items[j];
    double state_tanh = itanh(step->out_c->items[j]);

    // By the hidden state, and through it and the next step by the cell state.
    double by_h = workspace->d_h->items[j];
    double by_c = workspace->d_c->items[j] + (by_h * o * (1.0 - (state_tanh * state_tanh)));

    // By the sum of each gate.
    workspace->d_o->items[j] = by_h * state_tanh * o * (1.0 - o);
    workspace->d_f->items[j] = by_c * step->in_c->items[j] * f * (1.0 - f);
    workspace->d_i->items[j] = by_c * g * i * (1.0 - i);
    workspace->d_g->items[j] = by_c * i * (1.0 - (g * g));

    // By the cell state before the step.
    workspace->d_c->items[j] = by_c * f;
  }
}

/** {@inheritdoc} */
void lstm_internal_cell_compute_step_gradients(struct lstm_cell *cell, const struct lstm_cell_timestamp *step, double scale, struct lstm_cell_trainable_params *gradients) {
  const struct lstm_cell_trainable_params *params = cell->params;
  struct lstm_cell_workspace *workspace = cell->workspace;

  // The output's part, when an answer was expected at this step.
  if (step->has_answer != 0) {
    for (int i = 0; i < cell->output_size; i++) {
      workspace->d_y->items[i] = scale * step->error->items[i];
    }
    add_dense_gradient(workspace->d_y, step->out_h, gradients->w_y, gradients->b_y);
    add_input_gradient(params->w_y, workspace->d_y, workspace->d_h);
  }

  // The part of each gate.
  compute_gate_gradients(step, workspace);
  add_dense_gradient(workspace->d_f, step->cache_x, gradients->w_f, gradients->b_f);
  add_dense_gradient(workspace->d_i, step->cache_x, gradients->w_i, gradients->b_i);
  add_dense_gradient(workspace->d_g, step->cache_x, gradients->w_c, gradients->b_c);
  add_dense_gradient(workspace->d_o, step->cache_x, gradients->w_o, gradients->b_o);

  // The hidden state before the step reached the loss through all four gates.
  for (int j = 0; j < cell->states_size; j++) {
    workspace->d_h->items[j] = 0.0;
  }
  add_input_gradient(params->w_f, workspace->d_f, workspace->d_h);
  add_input_gradient(params->w_i, workspace->d_i, workspace->d_h);
  add_input_gradient(params->w_c, workspace->d_g, workspace->d_h);
  add_input_gradient(params->w_o, workspace->d_o, workspace->d_h);
}
