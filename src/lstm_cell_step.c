/**
 * @file lstm_cell_step.c
 * @brief The memory of one step of a sequence: its states, its gates and its output. The cell makes one
 *   for each step of its longest sequence, and uses it again for every later sequence.
 */

#include <allocator.h>
#include "lstm_cell_step.h"
#include "lstm_vectors.h"

/**
 * Create the vectors of a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 * @param struct lstm_cell_timestamp *step
 *   The step.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing.
 */
static int create_step_vectors(const struct lstm_cell *cell, struct lstm_cell_timestamp *step) {
  struct vector **const states[] = {&step->in_h, &step->in_c, &step->out_h, &step->out_c};
  struct vector **const outputs[] = {&step->output, &step->raw_output, &step->error};
  struct vector **const gates[] = {&step->cache_f, &step->cache_i, &step->cache_c, &step->cache_o};
  struct vector **const gate_inputs[] = {&step->cache_x};
  int status = lstm_internal_create_vectors(states, sizeof(states) / sizeof(states[0]), cell->states_size);
  status |= lstm_internal_create_vectors(outputs, sizeof(outputs) / sizeof(outputs[0]), cell->output_size);
  status |= lstm_internal_create_vectors(gates, sizeof(gates) / sizeof(gates[0]), cell->states_size);
  status |= lstm_internal_create_vectors(gate_inputs, 1, cell->input_size + cell->states_size);
  return status;
}

/** {@inheritdoc} */
struct lstm_cell_timestamp *lstm_internal_cell_step_create(const struct lstm_cell *cell) {
  struct lstm_cell_timestamp *step = allocator_allocate_zeroed(1, sizeof *step);
  if (step == NULL) {
    return NULL;
  }
  if (create_step_vectors(cell, step) != 0) {
    lstm_internal_cell_step_destroy(step);
    return NULL;
  }
  return step;
}

/** {@inheritdoc} */
void lstm_internal_cell_step_destroy(struct lstm_cell_timestamp *step) {
  // vector_destroy() does nothing for NULL.
  vector_destroy(step->in_h);
  vector_destroy(step->in_c);
  vector_destroy(step->out_h);
  vector_destroy(step->out_c);
  vector_destroy(step->output);
  vector_destroy(step->raw_output);
  vector_destroy(step->error);
  vector_destroy(step->cache_f);
  vector_destroy(step->cache_i);
  vector_destroy(step->cache_c);
  vector_destroy(step->cache_o);
  vector_destroy(step->cache_x);
  allocator_free(step);
}
