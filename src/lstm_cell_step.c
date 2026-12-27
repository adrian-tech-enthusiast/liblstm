#include <allocator.h>
#include "lstm_cell_step.h"

/**
 * Tell whether one of a step's vectors is missing.
 *
 * @param const struct lstm_cell_timestamp *timestamp
 *   The step.
 *
 * @return int
 *   1 when one of them is NULL; otherwise 0.
 */
static int has_null_vector(const struct lstm_cell_timestamp *timestamp) {
  if (timestamp->in_h == NULL || timestamp->in_c == NULL || timestamp->out_h == NULL || timestamp->out_c == NULL || timestamp->output == NULL || timestamp->raw_output == NULL || timestamp->error == NULL || timestamp->cache_f == NULL || timestamp->cache_i == NULL || timestamp->cache_c == NULL || timestamp->cache_o == NULL || timestamp->cache_x == NULL) {
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_cell_timestamp *lstm_internal_cell_step_create(const struct lstm_cell *cell) {
  struct lstm_cell_timestamp *timestamp = allocator_allocate(1, sizeof *timestamp);
  if (timestamp == NULL) {
    return NULL;
  }

  // The states before and after the step.
  timestamp->in_h = vector_create(cell->states_size);
  timestamp->in_c = vector_create(cell->states_size);
  timestamp->out_h = vector_create(cell->states_size);
  timestamp->out_c = vector_create(cell->states_size);

  // The output, and how wrong it is.
  timestamp->output = vector_create(cell->output_size);
  timestamp->raw_output = vector_create(cell->output_size);
  timestamp->error = vector_create(cell->output_size);
  timestamp->has_answer = 0;

  // The gates, and what they read.
  timestamp->cache_f = vector_create(cell->states_size);
  timestamp->cache_i = vector_create(cell->states_size);
  timestamp->cache_c = vector_create(cell->states_size);
  timestamp->cache_o = vector_create(cell->states_size);
  timestamp->cache_x = vector_create(cell->input_size + cell->states_size);
  if (has_null_vector(timestamp) != 0) {
    lstm_internal_cell_step_destroy(timestamp);
    return NULL;
  }
  return timestamp;
}

/** {@inheritdoc} */
void lstm_internal_cell_step_destroy(struct lstm_cell_timestamp *timestamp) {
  // vector_destroy() does nothing for NULL.
  vector_destroy(timestamp->in_h);
  vector_destroy(timestamp->in_c);
  vector_destroy(timestamp->out_h);
  vector_destroy(timestamp->out_c);
  vector_destroy(timestamp->output);
  vector_destroy(timestamp->raw_output);
  vector_destroy(timestamp->error);
  vector_destroy(timestamp->cache_f);
  vector_destroy(timestamp->cache_i);
  vector_destroy(timestamp->cache_c);
  vector_destroy(timestamp->cache_o);
  vector_destroy(timestamp->cache_x);
  allocator_free(timestamp);
}
