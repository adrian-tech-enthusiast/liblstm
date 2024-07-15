#include <stdlib.h>
#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"

/**
 * Serializes weights to a JSON object.
 *
 * @param weights Pointer to the matrix containing the weights.
 * @param name Name of the JSON key for the weights.
 *
 * @return struct json*
 *   Returns a pointer to the created JSON object on success, or NULL on failure.
 */
static struct json *_serialize_weights(struct matrix *weights, const char *name) {
  struct json *jmatrix = matrix_serialize_to_json(weights);
  if (jmatrix == NULL) {
    return NULL;
  }
  struct json *json_weights = json_object(name, jmatrix);
  if (json_weights == NULL) {
    json_destroy(jmatrix);
    return NULL;
  }
  return json_weights;
}

/**
 * Serializes bias to a JSON object.
 *
 * @param bias Pointer to the vector containing the bias.
 * @param name Name of the JSON key for the bias.
 *
 * @return struct json*
 *   Returns a pointer to the created JSON object on success, or NULL on failure.
 */
static struct json *_serialize_bias(struct vector *bias, const char *name) {
  struct json *jvector = vector_serialize_to_json(bias);
  if (jvector == NULL) {
    return NULL;
  }
  struct json *json_bias = json_object(name, jvector);
  if (json_bias == NULL) {
    json_destroy(jvector);
    return NULL;
  }
  return json_bias;
}

/**
 * Serializes properties of an LSTM cell to a JSON object.
 *
 * This function serializes the properties of an LSTMCell structure and adds them as key-value
 * pairs to a provided JSON object.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTMCell structure containing the properties to serialize.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized properties will be added.
 *
 * @return int
 *   Returns 0 if all properties were successfully serialized and added to the JSON object,
 *   otherwise returns 1 if any serialization or addition failed.
 */
static int _lstm_serialize_properties(struct LSTMCell *cell, struct json *json_cell) {
  // Add property: units.
  struct json *units = json_object_number("units", (const double)cell->units);
  if (units == NULL) {
    return 1;
  }
  json_push(json_cell, units);
  // Add property: input_size.
  struct json *input_size = json_object_number("input_size", (const double)cell->input_size);
  if (input_size == NULL) {
    return 1;
  }
  json_push(json_cell, input_size);
  // Add property: output_size.
  struct json *output_size = json_object_number("output_size", (const double)cell->output_size);
  if (output_size == NULL) {
    return 1;
  }
  json_push(json_cell, output_size);
  // Add property: cell_state_size.
  struct json *cell_state_size = json_object_number("cell_state_size", (const double)cell->cell_state_size);
  if (cell_state_size == NULL) {
    return 1;
  }
  json_push(json_cell, cell_state_size);
  // Add property: hidden_size.
  struct json *hidden_size = json_object_number("hidden_size", (const double)cell->hidden_size);
  if (hidden_size == NULL) {
    return 1;
  }
  json_push(json_cell, hidden_size);
  // Add property: offset.
  struct json *offset = json_object_number("offset", (const double)cell->offset);
  if (offset == NULL) {
    return 1;
  }
  json_push(json_cell, offset);
  // Add property: learning_rate.
  struct json *learning_rate = json_object_number_string("learning_rate", (const double)cell->learning_rate);
  if (learning_rate == NULL) {
    return 1;
  }
  json_push(json_cell, learning_rate);
  // Return success reponse.
  return 0;
}

/**
 * Serializes the trainable parameters of an LSTM cell to a JSON object.
 *
 * This function takes an LSTMCell structure and serializes its trainable parameters,
 * adding them as key-value pairs to a provided JSON object. Trainable parameters typically
 * include weights and biases that are updated during the training process of the LSTM model.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTMCell structure containing the trainable parameters to serialize.
 *   The structure must be properly initialized and contain valid data.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized parameters will be added.
 *   This object should be pre-allocated and ready to receive the new key-value pairs.
 *
 * @return int
 *   Returns 0 if all trainable parameters were successfully serialized and added to the
 *   JSON object. Returns 1 if any serialization or addition failed, which can occur if
 *   memory allocation fails or if there is an issue with the JSON object.
 */
static int _lstm_serialize_trainable_params(struct LSTMCell *cell, struct json *json_cell) {
  // Validate input parameters.
  if (cell == NULL || json_cell == NULL) {
    return 1;
  }
  struct LSTMCellTrainableParams *params = cell->params;
  if (params == NULL) {
    // Cell has not trainable params defined yet, stop here.
    return 0;
  }
  // Create the JSON object for the trainable parameters.
  struct json *json_params = json_object("LSTMCellTrainableParams", NULL);
  if (json_params == NULL) {
    return 1;
  }
  // Serialize and add each trainable parameter to the JSON object.
  // 1. Forget Gate weights (w_f)
  struct json *json_w_f = _serialize_weights(params->w_f, "w_f");
  if (json_w_f == NULL) {
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_w_f);
  // 2. Forget Gate bias (b_f).
  struct json *json_b_f = _serialize_bias(params->b_f, "b_f");
  if (json_b_f == NULL) {
    json_destroy(json_w_f);
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_b_f);
  // 3. Input Gate weights (w_i)
  struct json *json_w_i = _serialize_weights(params->w_i, "w_i");
  if (json_w_i == NULL) {
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_w_i);
  // 4. Input Gate bias (b_i)
  struct json *json_b_i = _serialize_bias(params->b_i, "b_i");
  if (json_b_i == NULL) {
    json_destroy(json_w_i);
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_b_i);
  // 5. Candidate Gate weights (w_c)
  struct json *json_w_c = _serialize_weights(params->w_c, "w_c");
  if (json_w_c == NULL) {
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_w_c);
  // 6. Candidate Gate bias (b_c)
  struct json *json_b_c = _serialize_bias(params->b_c, "b_c");
  if (json_b_c == NULL) {
    json_destroy(json_w_c);
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_b_c);
  // 7. Output Gate weights (w_o)
  struct json *json_w_o = _serialize_weights(params->w_o, "w_o");
  if (json_w_o == NULL) {
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_w_o);
  // 8. Output Gate bias (b_o)
  struct json *json_b_o = _serialize_bias(params->b_o, "b_o");
  if (json_b_o == NULL) {
    json_destroy(json_w_o);
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_b_o);
  // 9. Cell Output weights (w_y)
  struct json *json_w_y = _serialize_weights(params->w_y, "w_y");
  if (json_w_y == NULL) {
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_w_y);
  // 10. Cell Output bias (b_y)
  struct json *json_b_y = _serialize_bias(params->b_y, "b_y");
  if (json_b_y == NULL) {
    json_destroy(json_w_y);
    json_destroy(json_params);
    return 1;
  }
  json_push(json_params, json_b_y);
  // Add the JSON params to the parent JSON object.
  json_push(json_cell, json_params);
  // Return success reponse.
  return 0;
}

/**
 * Serializes a single LSTM cell timestamp to a JSON object.
 *
 * This function takes an LSTMCellTimestamp structure and serializes its properties,
 * adding them as key-value pairs to a provided JSON object.
 *
 * @param struct LSTMCellTimestamp *timestamp
 *   Pointer to the LSTMCellTimestamp structure containing the properties to serialize.
 * @param struct json *jtimestamp
 *   Pointer to the JSON object where the serialized properties will be added.
 *
 * @return int
 *   Returns 0 if all properties were successfully serialized and added to the JSON object,
 *   otherwise returns 1 if any serialization or addition failed.
 */
static int _lstm_serialize_timestamp(struct LSTMCellTimestamp *timestamp, struct json *jtimestamp) {
  if (timestamp == NULL || jtimestamp == NULL) {
    return 1;
  }
  // Add the ID property of the timestamp.
  json_push(jtimestamp, json_object_number("id", (const double)timestamp->id));
  // Serialize and add the input hidden state (in_h).
  struct json *jin_h = vector_serialize_to_json(timestamp->in_h);
  if (jin_h == NULL) {
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("in_h", jin_h));
  // Serialize and add the input cell state (in_c).
  struct json *jin_c = vector_serialize_to_json(timestamp->in_c);
  if (jin_c == NULL) {
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("in_c", jin_c));
  // Serialize and add the output hidden state (out_h).
  struct json *jout_h = vector_serialize_to_json(timestamp->out_h);
  if (jout_h == NULL) {
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("out_h", jout_h));
  // Serialize and add the output cell state (out_c).
  struct json *jout_c = vector_serialize_to_json(timestamp->out_c);
  if (jout_c == NULL) {
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("out_c", jout_c));
  // Serialize and add the output value (output).
  struct json *joutput = vector_serialize_to_json(timestamp->output);
  if (joutput == NULL) {
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("output", joutput));
  // Serialize and add the forget gate cache (cache_f).
  struct json *jcache_f = vector_serialize_to_json(timestamp->cache_f);
  if (jcache_f == NULL) {
    json_destroy(joutput);
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("cache_f", jcache_f));

  // Serialize and add the input gate cache (cache_i).
  struct json *jcache_i = vector_serialize_to_json(timestamp->cache_i);
  if (jcache_i == NULL) {
    json_destroy(jcache_f);
    json_destroy(joutput);
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("cache_i", jcache_i));
  // Serialize and add the candidate gate cache (cache_c).
  struct json *jcache_c = vector_serialize_to_json(timestamp->cache_c);
  if (jcache_c == NULL) {
    json_destroy(jcache_i);
    json_destroy(jcache_f);
    json_destroy(joutput);
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("cache_c", jcache_c));
  // Serialize and add the output gate cache (cache_o).
  struct json *jcache_o = vector_serialize_to_json(timestamp->cache_o);
  if (jcache_o == NULL) {
    json_destroy(jcache_c);
    json_destroy(jcache_i);
    json_destroy(jcache_f);
    json_destroy(joutput);
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("cache_o", jcache_o));
  // Serialize and add the input and previous hidden state cache (cache_x).
  struct json *jcache_x = vector_serialize_to_json(timestamp->cache_x);
  if (jcache_x == NULL) {
    json_destroy(jcache_o);
    json_destroy(jcache_c);
    json_destroy(jcache_i);
    json_destroy(jcache_f);
    json_destroy(joutput);
    json_destroy(jout_c);
    json_destroy(jout_h);
    json_destroy(jin_c);
    json_destroy(jin_h);
    json_destroy(jtimestamp);
    return 1;
  }
  json_push(jtimestamp, json_object("cache_x", jcache_x));
  // Return success response.
  return 0;
}

/**
 * Serializes the timestamps of an LSTM cell to a JSON object.
 *
 * This function takes an LSTMCell structure and serializes its timestamps,
 * adding them as key-value pairs to a provided JSON object.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTMCell structure containing the timestamps to serialize.
 *   The structure must be properly initialized and contain valid data.
 * @param struct json *jcell
 *   Pointer to the JSON object where the serialized timestamps will be added.
 *   This object should be pre-allocated and ready to receive the new key-value pairs.
 *
 * @return int
 *   Returns 0 if all timestamps were successfully serialized and added to the
 *   JSON object. Returns 1 if any serialization or addition failed, which can occur if
 *   memory allocation fails or if there is an issue with the JSON object.
 */
static int _lstm_serialize_timestamps(struct LSTMCell *cell, struct json *jcell) {
  // Validate input parameters.
  if (cell == NULL || jcell == NULL) {
    return 1;
  }
  // Validate if timestamps are present.
  if (cell->timestamps == NULL || cell->units <= 0) {
    return 0;
  }
  // Create the JSON array for the timestamps.
  struct json *jtimestamps = json_object("timestamps", NULL);
  if (jtimestamps == NULL) {
    return 1;
  }
  // Serialize each timestamp and add it to the JSON array.
  for (int i = 0; i < cell->units; ++i) {
    struct LSTMCellTimestamp *timestamp = cell->timestamps[i];
    if (timestamp == NULL) {
      continue;
    }
    // Create JSON object for the current timestamp.
    struct json *jtimestamp = json_array();
    // Serialize the current timestamp.
    if (_lstm_serialize_timestamp(timestamp, jtimestamp) == 1) {
      json_destroy(jtimestamp);
      json_destroy(jtimestamps);
      return 1;
    }

    // Add the serialized timestamp object to the timestamps array.
    json_push(jtimestamps, jtimestamp);
  }

  // Add the JSON timestamps array to the parent JSON object.
  json_push(jcell, jtimestamps);
  // Return success response.
  return 0;
}

/**
 * {@inheritdoc}
 */
char *lstm_serialize(struct LSTMCell *cell) {
  // Set the cell.
  struct json *json_cell = json_object("LSTMCell", NULL);
  if (json_cell == NULL) {
    return NULL;
  }
  // Serializes properties of the LSTM cell to the JSON object.
  if (_lstm_serialize_properties(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Serializes trainable params of the LSTM cell to the JSON object.
  if (_lstm_serialize_trainable_params(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Serializes timestamp of the LSTM cell to the JSON object.
  if (_lstm_serialize_timestamps(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Encode the JSON object.
  char *data = json_encode(json_cell);
  if (data == NULL) {
    json_destroy(json_cell);
    return NULL;
  }
  // Free the memory.
  json_destroy(json_cell);
  // Return the serialize data.
  return data;
}
