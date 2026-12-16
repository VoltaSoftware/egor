use crate::{color::Color, math::Rect};
use egor_render::{batch::GeometryBatch, instance::Instance, vertex::Vertex};
use glam::{Mat2, Vec2, vec2};
use lyon::{
    geom::euclid::Point2D,
    math::{Box2D, Point, point},
    path::{Builder, Path, Winding},
    tessellation::{
        FillTessellator, FillVertex, StrokeOptions, StrokeTessellator, StrokeVertex,
        geometry_builder::{BuffersBuilder, VertexBuffers},
    },
};

pub use lyon::path::builder::BorderRadii;

const MIN_THICKNESS: f32 = 0.001;

pub(crate) struct BatchEntry {
    pub texture_id: Option<usize>,
    pub shader_id: Option<usize>,
    pub scissor: Option<(u32, u32, u32, u32)>,
    pub camera_slot: u32,
    pub render_target: Option<usize>,
    pub replace_blend: bool,
    pub geometry: GeometryBatch,
}

pub struct PrimitiveBatch {
    batches: Vec<BatchEntry>,
    drained: Vec<BatchEntry>,
    recycled: Vec<GeometryBatch>,
    max_vertices: usize,
    max_indices: usize,
    scissor: Option<(u32, u32, u32, u32)>,
    camera_slot: u32,
    camera_matrices: Vec<[[f32; 4]; 4]>,
    camera_count: usize,
    render_target: Option<usize>,
    draw_depth: f32,
    has_rt_overrides: bool,
    pub(crate) replace_blend: bool,
}

impl Default for PrimitiveBatch {
    fn default() -> Self {
        Self::new(
            GeometryBatch::DEFAULT_MAX_VERTICES,
            GeometryBatch::DEFAULT_MAX_INDICES,
        )
    }
}

impl PrimitiveBatch {
    pub fn new(max_vertices: usize, max_indices: usize) -> Self {
        Self {
            batches: Vec::new(),
            drained: Vec::new(),
            recycled: Vec::new(),
            max_vertices,
            max_indices,
            scissor: None,
            camera_slot: 0,
            camera_matrices: Vec::new(),
            camera_count: 0,
            render_target: None,
            draw_depth: 0.0,
            has_rt_overrides: false,
            replace_blend: false,
        }
    }

    fn new_entry(&mut self, texture_id: Option<usize>, shader_id: Option<usize>) -> BatchEntry {
        self.new_entry_for_target(texture_id, shader_id, self.render_target)
    }

    fn new_entry_for_target(
        &mut self,
        texture_id: Option<usize>,
        shader_id: Option<usize>,
        render_target: Option<usize>,
    ) -> BatchEntry {
        if render_target.is_some() {
            self.has_rt_overrides = true;
        }
        let geometry = self
            .recycled
            .pop()
            .unwrap_or_else(|| GeometryBatch::new(self.max_vertices, self.max_indices));
        BatchEntry {
            texture_id,
            shader_id,
            scissor: self.scissor,
            camera_slot: self.camera_slot,
            render_target,
            replace_blend: self.replace_blend,
            geometry,
        }
    }

    /// Allocates space for vertices & indices in the current batch if it matches
    /// `texture_id` + `shader_id`, otherwise starts a new batch.
    /// Used by paths, polygons, and other baked geometry primitives
    pub(crate) fn allocate(
        &mut self,
        vert_count: usize,
        idx_count: usize,
        texture_id: Option<usize>,
        shader_id: Option<usize>,
    ) -> Option<(&mut [Vertex], &mut [u16], u16)> {
        // only reuse last batch if it matches and won't overflow
        if let Some(last) = self.batches.last()
            && !last.geometry.uses_sprite_slots()
            && last.texture_id == texture_id
            && last.shader_id == shader_id
            && last.scissor == self.scissor
            && last.camera_slot == self.camera_slot
            && last.render_target == self.render_target
            && last.replace_blend == self.replace_blend
            && !last.geometry.would_overflow(vert_count, idx_count)
        {
            return self
                .batches
                .last_mut()
                .unwrap()
                .geometry
                .try_allocate(vert_count, idx_count);
        }

        let entry = self.new_entry(texture_id, shader_id);
        self.batches.push(entry);
        self.batches
            .last_mut()
            .unwrap()
            .geometry
            .try_allocate(vert_count, idx_count)
    }

    /// Pushes an instance into the current batch if it matches `texture_id` + `shader_id`,
    /// otherwise starts a new batch. Preserves insertion order for correct draw ordering.
    pub(crate) fn push_instance(
        &mut self,
        instance: Instance,
        texture_id: Option<usize>,
        shader_id: Option<usize>,
    ) {
        self.push_instance_for_target(instance, texture_id, shader_id, self.render_target);
    }

    fn push_instance_for_target(
        &mut self,
        instance: Instance,
        texture_id: Option<usize>,
        shader_id: Option<usize>,
        render_target: Option<usize>,
    ) {
        if let Some(last) = self.batches.last_mut()
            && last.texture_id == texture_id
            && !last.geometry.uses_sprite_slots()
            && last.shader_id == shader_id
            && last.scissor == self.scissor
            && last.camera_slot == self.camera_slot
            && last.render_target == render_target
            && last.replace_blend == self.replace_blend
        {
            last.geometry.push_instance(instance);
            return;
        }

        let mut entry = self.new_entry_for_target(texture_id, shader_id, render_target);
        entry.geometry.push_instance(instance);
        self.batches.push(entry);
    }

    pub(crate) fn push_atlas_sprite(
        &mut self,
        atlas: usize,
        texture: usize,
        instance: Instance,
        capacity: usize,
        shader_id: Option<usize>,
    ) {
        if let Some(last) = self.batches.last_mut()
            && last.geometry.uses_sprite_slots()
            && last.shader_id == shader_id
            && last.texture_id == Some(atlas)
            && last.scissor == self.scissor
            && last.camera_slot == self.camera_slot
            && last.render_target == self.render_target
            && last
                .geometry
                .try_push_atlas_sprite(atlas, texture, instance, capacity)
        {
            return;
        }
        let mut entry = self.new_entry(Some(atlas), shader_id);
        let added = entry
            .geometry
            .try_push_atlas_sprite(atlas, texture, instance, capacity);
        debug_assert!(added);
        self.batches.push(entry);
    }

    /// Push an instance into the last batch WITHOUT checking if the batch key
    /// matches.  The caller MUST guarantee that `ensure_batch` was called
    /// first with the correct texture/shader, and that scissor/camera/RT
    /// have not changed since.  This eliminates 5 comparisons per tile.
    #[inline(always)]
    pub(crate) fn push_instance_unchecked(&mut self, instance: Instance) {
        // SAFETY invariant: caller guarantees last batch matches.
        // Dirty flag was already set by ensure_batch.
        if let Some(last) = self.batches.last_mut() {
            last.geometry.push_instance_no_dirty(instance);
        }
    }

    /// Ensure a batch exists for the given texture/shader combination.
    /// Call once before a sequence of `push_instance_unchecked` calls.
    /// Marks the batch dirty so individual pushes don't need to.
    /// Returns `true` if a new batch was created (for diagnostics).
    pub(crate) fn ensure_batch(
        &mut self,
        texture_id: Option<usize>,
        shader_id: Option<usize>,
    ) -> bool {
        if let Some(last) = self.batches.last_mut() {
            if last.texture_id == texture_id
                && !last.geometry.uses_sprite_slots()
                && last.shader_id == shader_id
                && last.scissor == self.scissor
                && last.camera_slot == self.camera_slot
                && last.render_target == self.render_target
                && last.replace_blend == self.replace_blend
            {
                last.geometry.mark_instances_dirty();
                return false;
            }
        }

        let entry = self.new_entry(texture_id, shader_id);
        self.batches.push(entry);
        self.batches
            .last_mut()
            .unwrap()
            .geometry
            .mark_instances_dirty();
        true
    }

    /// Iterates over active batch entries for drawing.
    /// Returns (texture_id, shader_id, scissor, &mut GeometryBatch) for each entry
    #[allow(dead_code)]
    pub(crate) fn iter_mut(
        &mut self,
    ) -> impl Iterator<
        Item = (
            Option<usize>,
            Option<usize>,
            Option<(u32, u32, u32, u32)>,
            &mut GeometryBatch,
        ),
    > {
        self.batches
            .iter_mut()
            .map(|e| (e.texture_id, e.shader_id, e.scissor, &mut e.geometry))
    }

    /// Set the scissor rect for subsequent draw commands.
    /// `None` disables scissoring. Forces a batch break when the scissor state changes.
    pub fn set_scissor(&mut self, rect: Option<(u32, u32, u32, u32)>) {
        self.scissor = rect;
    }

    /// Set the camera matrix for subsequent draw commands.
    /// Assigns a slot ID so the hot-path comparison is a single `u32` instead
    /// of a full 64-byte matrix comparison.
    pub fn set_camera_matrix(&mut self, mat: [[f32; 4]; 4]) {
        if let Some(idx) = self.camera_matrices[..self.camera_count]
            .iter()
            .position(|m| *m == mat)
        {
            self.camera_slot = (idx as u32) + 1;
        } else {
            if self.camera_count >= self.camera_matrices.len() {
                self.camera_matrices.push(mat);
            } else {
                self.camera_matrices[self.camera_count] = mat;
            }
            self.camera_count += 1;
            self.camera_slot = self.camera_count as u32;
        }
    }

    /// Reset the camera to the default egor camera (slot 0).
    pub fn reset_camera_matrix(&mut self) {
        self.camera_slot = 0;
    }

    /// Returns custom camera matrices collected this frame as a slice.
    /// Resets the count for next frame. Index 0 maps to GPU slot 1, etc.
    pub(crate) fn drain_camera_matrices(&mut self) -> &[[[f32; 4]; 4]] {
        self.camera_slot = 0;
        let count = self.camera_count;
        self.camera_count = 0;
        &self.camera_matrices[..count]
    }

    /// Drains all batch entries into owned data, including camera and scissor metadata.
    /// Clears the batch list. Used for render loops that need multiple render passes
    /// (e.g. camera changes that require uniform re-upload).
    /// Set the render target for subsequent draw commands.
    /// `None` means the main backbuffer.
    pub fn set_render_target(&mut self, id: Option<usize>) {
        self.render_target = id;
    }

    pub fn render_target(&self) -> Option<usize> {
        self.render_target
    }

    /// Set the depth value for subsequent draw commands.
    /// Used for GPU depth testing (LessOrEqual).
    pub fn set_draw_depth(&mut self, depth: f32) {
        self.draw_depth = depth;
    }

    pub fn set_replace_blend(&mut self, replace_blend: bool) {
        self.replace_blend = replace_blend;
    }

    /// Returns the current draw depth value.
    pub fn draw_depth(&self) -> f32 {
        self.draw_depth
    }

    /// Returns whether any batch targets an offscreen render target.
    pub(crate) fn has_rt_overrides(&self) -> bool {
        self.has_rt_overrides
    }

    /// Swaps the internal batch list with the drain buffer, returning the
    /// drain buffer (now containing this frame's batches). Both Vecs retain
    /// their heap allocations across frames, so no allocation occurs after
    /// the first few frames stabilize.
    pub(crate) fn drain_all(&mut self) -> Vec<BatchEntry> {
        self.has_rt_overrides = false;
        std::mem::swap(&mut self.batches, &mut self.drained);
        std::mem::take(&mut self.drained)
    }

    /// Return rendered batches so their GPU buffers can be reused next frame.
    /// Stores the now-empty Vec back into `drained` so its allocation is kept.
    pub(crate) fn recycle(&mut self, mut batches: Vec<BatchEntry>) {
        self.recycled.extend(batches.drain(..).map(|mut e| {
            e.geometry.clear();
            e.geometry
        }));
        // Preserve the Vec allocation for next frame's drain_all swap.
        debug_assert!(self.drained.is_empty());
        self.drained = batches;
    }

    /// Clears all batches, dropping their geometry
    #[allow(dead_code)]
    pub(crate) fn reset(&mut self) {
        if !self.batches.is_empty() {
            let drained = std::mem::take(&mut self.batches);
            self.recycle(drained);
        }
        self.scissor = None;
        self.camera_slot = 0;
        self.camera_count = 0;
        self.render_target = None;
        self.draw_depth = 0.0;
        self.has_rt_overrides = false;
    }

    /// Drops all cached geometry batches and GPU buffers.
    ///
    /// Normal frame reset keeps buffers alive for reuse. This is only for GPU
    /// device recreation, where buffers created by the old device must not be
    /// reused with the new one.
    pub(crate) fn drop_gpu_resources(&mut self) {
        self.batches.clear();
        self.drained.clear();
        self.recycled.clear();
        self.scissor = None;
        self.camera_slot = 0;
        self.camera_matrices.clear();
        self.camera_count = 0;
        self.render_target = None;
        self.draw_depth = 0.0;
        self.has_rt_overrides = false;
    }
}

/// Common anchor options
pub enum Anchor {
    Center,
    TopLeft,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_atlas_batches_split_at_capacity_and_state_changes() {
        let mut batch = PrimitiveBatch::default();
        let sprite = |x: f32| {
            Instance::new(
                [1., 0., 0., 1.],
                [x, 0., 0.],
                [1., 1., 1., 0.5],
                [0., 0., 1., 1.],
            )
            .with_texture_layer(5)
        };
        for (i, texture) in [2, 7, 2, 9, 7, 8, 1, 2].into_iter().enumerate() {
            batch.push_atlas_sprite(7, texture, sprite(i as f32), 4, None);
        }
        batch.set_scissor(Some((0, 0, 4, 4)));
        batch.push_atlas_sprite(7, 1, sprite(8.), 4, None);
        batch.push_atlas_sprite(7, 1, sprite(9.), 4, Some(2));
        batch.push_atlas_sprite(7, 2, sprite(10.), 4, Some(2));
        batch.push_atlas_sprite(7, 2, sprite(11.), 4, Some(3));
        // A regular draw of the same array must not enter the slot shader.
        assert!(batch.ensure_batch(Some(7), Some(3)));
        batch.push_instance_unchecked(sprite(12.));
        let entries = batch.drain_all();
        let runs: Vec<_> = entries
            .iter()
            .map(|b| b.geometry.instances().len())
            .collect();
        assert_eq!(runs, [6, 2, 1, 2, 1, 1]);
        assert_eq!(entries[3].shader_id, Some(2));
        assert_eq!(entries[4].shader_id, Some(3));
        let instances = entries.iter().flat_map(|b| b.geometry.instances());
        let layers: Vec<_> = instances
            .enumerate()
            .map(|(i, s)| {
                assert_eq!(s.translate[0], i as f32);
                s.texture_layer
            })
            .collect();
        assert_eq!(
            layers,
            [-1., 5., -1., -2., 5., -3., -1., -2., -1., -1., -2., -1., 5.]
        );
        batch.recycle(entries);
        batch.push_atlas_sprite(7, 9, sprite(0.), 4, None);
        assert_eq!(batch.batches[0].geometry.instances()[0].texture_layer, -1.);
    }

    #[test]
    fn drop_gpu_resources_clears_recycled_batches_and_state() {
        let mut batch = PrimitiveBatch::default();
        batch.set_scissor(Some((1, 2, 3, 4)));
        batch.set_draw_depth(0.75);
        batch.ensure_batch(Some(7), Some(3));
        batch.push_instance_unchecked(Instance::new(
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0; 4],
            [0.0, 0.0, 1.0, 1.0],
        ));

        let drained = batch.drain_all();
        assert_eq!(drained.len(), 1);
        batch.recycle(drained);
        assert_eq!(batch.recycled.len(), 1);

        batch.drop_gpu_resources();

        assert!(batch.batches.is_empty());
        assert!(batch.drained.is_empty());
        assert!(batch.recycled.is_empty());
        assert_eq!(batch.scissor, None);
        assert_eq!(batch.camera_slot, 0);
        assert_eq!(batch.camera_count, 0);
        assert_eq!(batch.render_target, None);
        assert_eq!(batch.draw_depth, 0.0);
        assert!(!batch.has_rt_overrides);
    }
}

/// Builder for (textured) rectangles, drawn on `Drop`
pub struct RectangleBuilder<'a> {
    batch: &'a mut PrimitiveBatch,
    shader_id: Option<usize>,
    anchor: Anchor,
    position: Vec2,
    size: Vec2,
    rotation: f32,
    color: Color,
    uvs: [f32; 4],
    tex_id: Option<usize>,
    texture_layer: u32,
    depth: f32,
}

/// Builds a rectangle with configurable position, size, color, anchor, rotation, & texture
impl<'a> RectangleBuilder<'a> {
    pub(crate) fn new(batch: &'a mut PrimitiveBatch, shader_id: Option<usize>) -> Self {
        let depth = batch.draw_depth();
        Self {
            batch,
            shader_id,
            anchor: Anchor::TopLeft,
            position: Vec2::ZERO,
            size: vec2(64.0, 64.0),
            rotation: 0.0,
            color: Color::WHITE,
            uvs: [0.0, 0.0, 1.0, 1.0],
            tex_id: None,
            texture_layer: 0,
            depth,
        }
    }
    /// Sets the position & size from a [`Rect`].
    pub fn with(mut self, rect: &Rect) -> Self {
        self.position = rect.position;
        self.size = rect.size;
        self
    }
    /// Sets the anchor point of the rectangle.
    /// Defaults to [`Anchor::TopLeft`]
    pub fn anchor(mut self, anchor: Anchor) -> Self {
        self.anchor = anchor;
        self
    }
    /// Sets the world-space position of the rectangle
    pub fn at(mut self, position: impl Into<Vec2>) -> Self {
        self.position = position.into();
        self
    }
    /// Sets the size of the rectangle
    pub fn size(mut self, size: Vec2) -> Self {
        self.size = size;
        self
    }
    /// Sets the color of the rectangle
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
    /// Sets rotation (in radians) around the rectangle's center
    /// 0 radians points up (positive Y), increasing clockwise
    pub fn rotate(mut self, angle: f32) -> Self {
        self.rotation = angle + std::f32::consts::FRAC_PI_2;
        self
    }
    /// Sets the texture ID for the rectangle
    pub fn texture(mut self, id: usize) -> Self {
        self.tex_id = Some(id);
        self
    }
    /// Custom UV coordinates as (u0, v0, u1, v1).
    /// Defaults to full texture coverage [0, 0, 1, 1]
    pub fn texture_layer(mut self, layer: u32) -> Self {
        self.texture_layer = layer;
        self
    }

    pub fn uv(mut self, coords: [f32; 4]) -> Self {
        self.uvs = coords;
        self
    }
}

impl Drop for RectangleBuilder<'_> {
    fn drop(&mut self) {
        let offset = match self.anchor {
            Anchor::TopLeft => Vec2::ZERO,
            Anchor::Center => -self.size / 2.0,
        };
        let center = self.position + offset + self.size / 2.0;
        let affine = if self.rotation == 0.0 {
            [self.size.x, 0.0, 0.0, self.size.y]
        } else {
            let rot = Mat2::from_angle(self.rotation);
            let (col0, col1) = (rot.x_axis * self.size.x, rot.y_axis * self.size.y);
            [col0.x, col0.y, col1.x, col1.y]
        };
        let color = self.color.components();

        self.batch.push_instance(
            Instance::new(affine, [center.x, center.y, self.depth], color, self.uvs)
                .with_texture_layer(self.texture_layer),
            self.tex_id,
            self.shader_id,
        );
    }
}

/// Builder for polygons, triangles, circles, n-gons. Drawn on `Drop`
pub struct PolygonBuilder<'a> {
    batch: &'a mut PrimitiveBatch,
    shader_id: Option<usize>,
    position: Vec2,
    rotation: f32,
    radius: f32,
    segments: usize,
    color: Color,
}

impl<'a> PolygonBuilder<'a> {
    pub(crate) fn new(batch: &'a mut PrimitiveBatch, shader_id: Option<usize>) -> Self {
        Self {
            batch,
            shader_id,
            position: Vec2::ZERO,
            rotation: 0.0,
            radius: 10.0,
            segments: 3,
            color: Color::WHITE,
        }
    }
    /// Sets the world-space position of the polygon
    pub fn at(mut self, pos: Vec2) -> Self {
        self.position = pos;
        self
    }
    /// Sets rotation in radians around the polygon's origin (default center)
    pub fn rotate(mut self, angle: f32) -> Self {
        self.rotation = angle;
        self
    }
    /// Set radius for a circle or regular n-gon
    pub fn radius(mut self, r: f32) -> Self {
        self.radius = r;
        self
    }
    /// Set number of segments for circles/n-gons
    pub fn segments(mut self, segments: usize) -> Self {
        self.segments = segments.max(3);
        self
    }
    /// Sets the color of the polygon
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
}

impl Drop for PolygonBuilder<'_> {
    fn drop(&mut self) {
        let r = self.radius;
        let points: Vec<Vec2> = (0..self.segments)
            .map(|i| {
                let t = i as f32 / self.segments as f32 * std::f32::consts::TAU;
                Vec2::new(t.cos(), t.sin()) * r
            })
            .collect();

        let rot = Mat2::from_angle(self.rotation);
        let center = self.position;
        let color = self.color.components();
        let vert_count = points.len();
        let idx_count = (points.len().saturating_sub(2)) * 3;

        if let Some((verts, indices, base)) =
            self.batch
                .allocate(vert_count, idx_count, None, self.shader_id)
        {
            for (i, p) in points.iter().enumerate() {
                let world = rot * *p + center;
                verts[i] = Vertex::new(world.into(), color, [0.0, 0.0]);
            }

            for i in 0..points.len().saturating_sub(2) {
                let offset = i * 3;
                indices[offset] = base;
                indices[offset + 1] = base + (i as u16 + 1);
                indices[offset + 2] = base + (i as u16 + 2);
            }
        }
    }
}

/// Builder for stroked paths (polylines)
///
/// Expands each line segment into quad (triangle) geometry on `Drop`
pub struct PolylineBuilder<'a> {
    batch: &'a mut PrimitiveBatch,
    shader_id: Option<usize>,
    position: Vec2,
    rotation: f32,
    points: Vec<Vec2>,
    thickness: f32,
    color: Color,
    closed: bool,
}

impl<'a> PolylineBuilder<'a> {
    pub(crate) fn new(batch: &'a mut PrimitiveBatch, shader_id: Option<usize>) -> Self {
        Self {
            batch,
            shader_id,
            position: Vec2::ZERO,
            rotation: 0.0,
            points: vec![vec2(0.0, 0.0), vec2(10.0, 0.0)],
            thickness: 1.0,
            color: Color::WHITE,
            closed: false,
        }
    }
    /// Sets the world-space position of the polyline
    pub fn at(mut self, pos: Vec2) -> Self {
        self.position = pos;
        self
    }
    /// Sets rotation in radians around the polyline origin
    pub fn rotate(mut self, angle: f32) -> Self {
        self.rotation = angle;
        self
    }
    /// Sets the points of the polyline
    /// At least two points are required to generate geometry
    pub fn points(mut self, pts: &[Vec2]) -> Self {
        self.points.clear();
        self.points.extend_from_slice(pts);
        self
    }
    /// Sets the stroke thickness in world units
    pub fn thickness(mut self, t: f32) -> Self {
        self.thickness = t.max(MIN_THICKNESS);
        self
    }
    /// Sets the color of the polyline
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        self
    }
    /// When enabled, the last point is connected back to the first
    pub fn closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }
}

impl Drop for PolylineBuilder<'_> {
    fn drop(&mut self) {
        let n = self.points.len();
        if n < 2 {
            return;
        }

        let rot = Mat2::from_angle(self.rotation);
        let color = self.color.components();
        let segments = if self.closed { n } else { n - 1 };
        let vert_count = segments * 4;
        let idx_count = segments * 6;

        if let Some((verts, indices, mut base)) =
            self.batch
                .allocate(vert_count, idx_count, None, self.shader_id)
        {
            let mut vi = 0;
            let mut ii = 0;

            for s in 0..segments {
                let a = self.points[s];
                let b = self.points[(s + 1) % n]; // wraps if closed

                let dir = (b - a).normalize();
                let nrm = vec2(-dir.y, dir.x) * (self.thickness * 0.5);

                let p = [
                    rot * (a + nrm) + self.position,
                    rot * (a - nrm) + self.position,
                    rot * (b - nrm) + self.position,
                    rot * (b + nrm) + self.position,
                ];

                for &pos in &p {
                    verts[vi] = Vertex::new(pos.into(), color, [0.0, 0.0]);
                    vi += 1;
                }

                indices[ii..ii + 6].copy_from_slice(&[
                    base,
                    base + 1,
                    base + 2,
                    base + 2,
                    base + 3,
                    base,
                ]);
                ii += 6;
                base += 4;
            }
        }
    }
}

/// Builder for constructing and submitting a vector path
///
/// Internally this wraps a `lyon::path::Builder` and records path commands
/// (`begin`, `line_to`, `quad_to`, etc). On drop:
///
/// - Any open subpath is automatically ended (non-closed).
/// - The path is tessellated (fill and/or stroke).
/// - World transform (scale → rotation → translation) is applied.
/// - Final vertices/indices are written into the batch.
///
/// Users must call `begin()` before issuing path commands
pub struct PathBuilder<'a> {
    batch: &'a mut PrimitiveBatch,
    shader_id: Option<usize>,
    position: Vec2,
    rotation: f32,
    scale: Vec2,
    thickness: f32,
    stroke_color: Option<Color>,
    fill_color: Option<Color>,
    path_open: bool,
    builder: Builder,
}

impl<'a> PathBuilder<'a> {
    pub(crate) fn new(batch: &'a mut PrimitiveBatch, shader_id: Option<usize>) -> Self {
        Self {
            batch,
            shader_id,
            position: Vec2::ZERO,
            rotation: 0.0,
            scale: Vec2::ONE,
            thickness: 1.0,
            stroke_color: None,
            fill_color: None,
            path_open: false,
            builder: Path::builder(),
        }
    }

    /// Sets the world-space translation of the path
    pub fn at(mut self, pos: Vec2) -> Self {
        self.position = pos;
        self
    }
    /// Sets rotation in radians around the local origin (0,0)
    pub fn rotate(mut self, angle: f32) -> Self {
        self.rotation = angle;
        self
    }
    /// Sets the scale of the path
    pub fn scale(mut self, scale: Vec2) -> Self {
        self.scale = scale;
        self
    }
    /// Sets the stroke thickness in world units
    pub fn thickness(mut self, t: f32) -> Self {
        self.thickness = t.max(MIN_THICKNESS);
        self
    }
    /// Sets the stroke color of the path
    pub fn stroke_color(mut self, color: Color) -> Self {
        self.stroke_color = Some(color);
        self
    }
    /// Sets the fill color for the path
    pub fn fill_color(mut self, color: Color) -> Self {
        self.fill_color = Some(color);
        self
    }

    /// Begins a new subpath at the given local coordinate.
    /// Must be called before any `line_to`/`quad_to`/`cubic_to` commands.
    /// Automatically marks `path_open` as true to track subpath state
    pub fn begin(mut self, p: Vec2) -> Self {
        self.builder.begin(point(p.x, p.y));
        self.path_open = true;
        self
    }
    /// Adds a straight line to the current subpath.
    /// `begin()` must have been called first
    pub fn line_to(mut self, p: Vec2) -> Self {
        self.builder.line_to(point(p.x, p.y));
        self
    }
    /// Adds a quadratic bezier curve to the current subpath.
    /// `ctrl` is the control point, `to` is the end point.
    /// Requires an open subpath (`begin()` called)
    pub fn quad_to(mut self, ctrl: Vec2, to: Vec2) -> Self {
        self.builder
            .quadratic_bezier_to(point(ctrl.x, ctrl.y), point(to.x, to.y));
        self
    }
    /// Adds a cubic bezier curve to the current subpath.
    /// `c1` and `c2` are control points, `to` is the end point.
    /// Requires an open subpath (`begin()` called)
    pub fn cubic_to(mut self, c1: Vec2, c2: Vec2, to: Vec2) -> Self {
        self.builder
            .cubic_bezier_to(point(c1.x, c1.y), point(c2.x, c2.y), point(to.x, to.y));
        self
    }
    /// Closes the current subpath and marks it as closed.
    /// Internally calls `end(true)` on the lyon builder and updates `path_open`
    pub fn close(mut self) -> Self {
        self.builder.end(true);
        self.path_open = false;
        self
    }

    /// Adds a rectangle to the path
    pub fn rect(mut self, size: Vec2) -> Self {
        self.builder.add_rectangle(
            &Box2D::new(Point2D::new(0.0, 0.0), Point2D::new(size.x, size.y)),
            Winding::Positive,
        );
        self
    }
    /// Adds a rounded rectangle to the path, optionally specifying per-corner radii
    pub fn round_rect(mut self, size: Vec2, radii: Option<BorderRadii>) -> Self {
        let rect = Box2D::new(Point2D::new(0.0, 0.0), Point2D::new(size.x, size.y));

        let radii = radii.unwrap_or(BorderRadii {
            top_left: 0.0,
            top_right: 0.0,
            bottom_left: 0.0,
            bottom_right: 0.0,
        });

        self.builder
            .add_rounded_rectangle(&rect, &radii, Winding::Positive);

        self
    }
    /// Adds a circle to the path
    pub fn circle(mut self, radius: f32) -> Self {
        self.builder
            .add_circle(Point::new(0.0, 0.0), radius, Winding::Positive);
        self
    }
}

impl Drop for PathBuilder<'_> {
    fn drop(&mut self) {
        if self.path_open {
            self.builder.end(false);
        }
        let path = std::mem::take(&mut self.builder).build();
        let mut geometry: VertexBuffers<Vertex, u16> = VertexBuffers::new();

        if let Some(fill_color) = self.fill_color {
            FillTessellator::new()
                .tessellate_path(
                    &path,
                    &Default::default(),
                    &mut BuffersBuilder::new(&mut geometry, |vertex: FillVertex| {
                        let [x, y] = vertex.position().to_array();
                        Vertex::new([x, y], fill_color.components(), [0.0, 0.0])
                    }),
                )
                .unwrap();
        }

        if let Some(stroke_color) = self.stroke_color {
            StrokeTessellator::new()
                .tessellate_path(
                    &path,
                    &StrokeOptions::default().with_line_width(self.thickness),
                    &mut BuffersBuilder::new(&mut geometry, |vertex: StrokeVertex| {
                        let [x, y] = vertex.position().to_array();
                        Vertex::new([x, y], stroke_color.components(), [0.0, 0.0])
                    }),
                )
                .unwrap();
        }

        let rot = Mat2::from_angle(self.rotation);
        let vert_count = geometry.vertices.len();
        let idx_count = geometry.indices.len();

        if let Some((verts, indices, base)) =
            self.batch
                .allocate(vert_count, idx_count, None, self.shader_id)
        {
            for (vi, mut vo) in geometry.vertices.into_iter().enumerate() {
                let mut p: Vec2 = vo.position.into();
                p = rot * (self.scale * p) + self.position;
                vo.position = p.to_array();
                verts[vi] = vo;
            }
            for (i, idx) in indices.iter_mut().enumerate().take(idx_count) {
                *idx = base + geometry.indices[i];
            }
        }
    }
}
