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
 * @file lstm_cell_workspace.h
 * @brief The memory of the backward pass, whose fields only that pass reads and writes.
 */

#ifndef LSTM_CELL_WORKSPACE_H
#define LSTM_CELL_WORKSPACE_H

#include "../include/lstm.h"

/**
 * What the backward pass keeps from one step to the one before it. The names are those of the
 * formulas at the top of lstm_cell_backward.c.
 */
struct lstm_cell_workspace {

  /**
   * The gradient of the loss by the hidden state.
   *
   * @var struct vector *d_h.
   */
  struct vector *d_h;

  /**
   * The gradient of the loss by the cell state.
   *
   * @var struct vector *d_c.
   */
  struct vector *d_c;

  /**
   * The gradient by the raw output.
   *
   * @var struct vector *d_y.
   */
  struct vector *d_y;

  /**
   * The gradient by the forget gate's sum, before its sigmoid.
   *
   * @var struct vector *d_f.
   */
  struct vector *d_f;

  /**
   * The gradient by the input gate's sum, before its sigmoid.
   *
   * @var struct vector *d_i.
   */
  struct vector *d_i;

  /**
   * The gradient by the candidate's sum, before its tanh.
   *
   * @var struct vector *d_g.
   */
  struct vector *d_g;

  /**
   * The gradient by the output gate's sum, before its sigmoid.
   *
   * @var struct vector *d_o.
   */
  struct vector *d_o;
};

/**
 * Create the workspace of a cell's sizes.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_workspace*
 *   The workspace, which lstm_internal_workspace_destroy() frees; otherwise NULL, when the memory
 *   is missing.
 */
struct lstm_cell_workspace* lstm_internal_workspace_create(const struct lstm_cell *cell);

/**
 * Free a workspace, also when only a part of it was created.
 *
 * @param struct lstm_cell_workspace *workspace
 *   The workspace, or NULL to do nothing.
 */
void lstm_internal_workspace_destroy(struct lstm_cell_workspace *workspace);

#endif // LSTM_CELL_WORKSPACE_H
