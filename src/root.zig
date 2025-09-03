const std = @import("std");
const fs = std.fs;
const testing = std.testing;
const Allocator = std.mem.Allocator;

pub const Idx = struct {
    dtype: DataType,
    dims: []const u32,
    bytes: []const u8,
    allocator: Allocator,

    const DataType = enum(u8) {
        u8 = 0x08,
        i8 = 0x09,
        i16 = 0x0B,
        i32 = 0x0C,
        f32 = 0x0D,
        f64 = 0x0E,
    };

    const Metadata = struct {
        type: DataType,
        dim_sizes: u8,
    };

    pub fn init(
        allocator: Allocator,
        rel_path: []const u8,
    ) !Idx {
        const file = try fs.cwd().openFile(
            rel_path,
            .{ .mode = .read_only },
        );
        defer file.close();

        const file_buffer = try allocator.alloc(u8, try file.getEndPos());
        defer allocator.free(file_buffer);
        var file_reader = file.reader(file_buffer);

        const reader = &file_reader.interface;
        const bytes = try reader.readAlloc(allocator, file_buffer.len);
        defer allocator.free(bytes);

        const metadata: Metadata = .{
            .type = @enumFromInt(bytes[2]),
            .dim_sizes = bytes[3],
        };

        const @"type" = metadata.type;

        const dims = try allocator.alloc(u32, metadata.dim_sizes);
        const dims_bytes: []i32 = @ptrCast(@alignCast(bytes[4 .. 4 * metadata.dim_sizes + 4]));

        for (0..dims.len) |index| {
            dims[index] = @intCast(std.mem.bigToNative(i32, dims_bytes[index]));
        }

        const buffer = try allocator.alloc(u8, bytes[4 * metadata.dim_sizes + 4 ..].len);

        for (0..buffer.len) |index| {
            buffer[index] = bytes[index + 4 * metadata.dim_sizes + 4];
        }

        return .{
            .dtype = @"type",
            .dims = dims,
            .bytes = buffer,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *const Idx) void {
        self.allocator.free(self.dims);
        self.allocator.free(self.bytes);
    }

    pub fn at(self: *const Idx, comptime T: type, indices: []const usize) T {
        if (indices.len != self.dims.len) @panic("mismatched length");
        var index: usize = 0;
        var base: usize = 1;
        for (1..self.dims.len + 1) |i| {
            const j = self.dims.len - i;
            index += base * indices[j];
            base *= self.dims[j];
        }

        const out: []const T = @ptrCast(@alignCast(self.bytes[index .. (index + 1) * @sizeOf(T)]));

        return std.mem.bigToNative(T, out[0]);
    }
};

test {
    const skip_test = true;
    if (skip_test) return error.SkipZigTest;

    // Uses MNIST handwritten digits data set

    testing.log_level = .debug;
    const images: Idx = try .init(testing.allocator, "images.idx");
    defer images.deinit();

    try testing.expectEqualSlices(u32, &.{ 60000, 28, 28 }, images.dims);
    std.log.debug("0 - (0, 0): {d}", .{images.at(u8, &.{ 0, 0, 0 })});

    const labels: Idx = try .init(testing.allocator, "labels.idx");
    defer labels.deinit();
    try testing.expectEqualSlices(u32, &.{60000}, labels.dims);
    std.log.debug("0 - {d}", .{labels.at(u8, &.{0})});
}
