#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace motion_control {
struct BoxTile {
  std::array<double, 3> center, size;
};

inline std::vector<BoxTile> box_tiles(const std::array<double, 3> &size, double limit) {
  for (double value : size)
    if (!std::isfinite(value) || value <= 0.) throw std::invalid_argument("invalid box size");
  if (!std::isfinite(limit) || limit <= 0.) throw std::invalid_argument("invalid tile size");
  const double nx = std::ceil(size[0]/limit), ny = std::ceil(size[1]/limit);
  if (!std::isfinite(nx*ny) || nx*ny > 4096.) throw std::invalid_argument("too many ground tiles");
  std::vector<BoxTile> tiles;
  for (int x = 0; x < static_cast<int>(nx); ++x)
    for (int y = 0; y < static_cast<int>(ny); ++y)
      tiles.push_back({{-size[0]/2.+(x+.5)*size[0]/nx,
                        -size[1]/2.+(y+.5)*size[1]/ny, 0.},
                       {size[0]/nx, size[1]/ny, size[2]}});
  return tiles;
}
}
