/**
 * @file lstm_cell_workspace.c
 * @brief The memory that the backward pass works in: a gradient for each state, for each gate and
 *   for the output. A cell creates it once, so that a training asks for none.
 */

#include <allocator.h>
#include "lstm_cell_workspace.h"
#include "lstm_vectors.h"

/** {@inheritdoc} */
struct lstm_cell_workspace* lstm_internal_workspace_create(const struct lstm_cell *cell) {
  struct lstm_cell_workspace *workspace = allocator_allocate_zeroed(1, sizeof(*workspace));
  if (workspace == NULL) {
    return NULL;
  }
  struct vector **const by_state[] = {&workspace->d_h, &workspace->d_c, &workspace->d_f, &workspace->d_i, &workspace->d_g, &workspace->d_o};
  struct vector **const by_output[] = {&workspace->d_y};
  int status = lstm_internal_create_vectors(by_state, sizeof(by_state) / sizeof(by_state[0]), cell->states_size);
  status |= lstm_internal_create_vectors(by_output, 1, cell->output_size);
  if (status != 0) {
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
