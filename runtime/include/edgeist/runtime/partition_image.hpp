#pragma once

// Partition images: the model image and the trainable image of one node of a cluster
// (doc/file_format.md, section 3.3).
//
// A cluster divides the layers of a model among its nodes (partition.hpp). With complete
// images every node stores every parameter, so the smallest node limits the size of the
// model. A partition image holds the parameter blocks of its own layers only, and the
// headers and predecessor tables of all layers: shapes, cuts and the graph are known on
// every node, and the planning functions (describe_partition, next_parameter_block,
// trainable_window, valid_partition_cuts) work on it as on the complete image. Its trainable
// image is its window of the complete trainable image, so the trainable images of the nodes
// of a partition table, one behind the other, are the complete trainable image.
//
// A runtime executes exactly the layers of its partition image (resolve_partition), and a
// cluster may mix complete images and partition images: its nodes compare the identity of
// the complete model (complete_model_fingerprint).
//
// write_partition_image() cuts a partition image out of the complete images, byte for byte
// as the exporter does (nmcm_common.nmcf.writer.write_partition). It allocates and is meant
// for hosts and tools; a device embeds the images that a host wrote.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

struct PartitionImages {
    std::vector<std::byte> model;
    std::vector<std::byte> trainable;
};

// Cuts the partition image of the layers [partition.first_layer, partition.last_layer)
// (last_layer kPartitionEnd: through the last layer) out of a complete layout-3 model image
// and its trainable image:
//
//   - the model header with flag bit 0 and the headerSize of header, offset table and
//     partition descriptor; the descriptor behind the offset table;
//   - every layer of the partition as it is in the complete image, padded with zeros to a
//     multiple of 4 bytes;
//   - every other layer as its header and its predecessor table, padded with zeros to a
//     multiple of 4 bytes, with the offsets that point into the bytes of the layer
//     (frozen blocks, masks, weight scales) set to 0;
//   - as trainable image the window of the partition in the complete trainable image.
//
// InvalidArgument for a layout-2 image, an image that is a partition image already, a range
// that is empty, lies outside the model or begins or ends inside a skip connection, and for a
// trainable image whose blocks are not stored in the order of their layers; the status of
// ModelView::validate for an invalid complete image.
[[nodiscard]] auto write_partition_image(ConstByteSpan model, ConstByteSpan trainable, PartitionConfig partition, PartitionImages& out) -> Status;

// The identity of the complete model that an image belongs to: model_fingerprint() of the
// image itself for a complete image, the CRC-32 that its partition descriptor records for a
// partition image. `info` is the validated description of `model`. The nodes of a cluster
// compare it when a session starts (doc/distributed_protocol.md); a checkpoint stays bound to
// the image of its own node (model_fingerprint() of that image).
[[nodiscard]] auto complete_model_fingerprint(const ModelInfo& info, ConstByteSpan model) noexcept -> std::uint32_t;

} // namespace edgeist
