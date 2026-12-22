// C++ reference harness for the Rust port. See README.md in this directory.
//
//   acl_cpp_reference dump [--all | --db] <clip.acl | dir>...    prints a hash of the decompressed output per clip
//   acl_cpp_reference bench [--cold] <clip.acl | dir>...   prints decompression times per clip
//   acl_cpp_reference write_raw <out dir | -> <clip.acl | file.sjson | dir>...   writes raw tracks as .acl.sjson track lists
//
// The Rust acl_bench tool has the same commands with the same output: keep both in sync.

#include <acl/core/ansi_allocator.h>
#include <acl/core/compressed_tracks.h>
#include <acl/core/track_writer.h>
#include <acl/decompression/decompress.h>
#include <acl/io/clip_reader.h>
#include <acl/io/clip_writer.h>
#include <acl/compression/convert.h>
#include <acl/compression/compress.h>
#include <acl/decompression/database/database.h>
#include <acl/decompression/database/impl/debug_database_streamer.h>

#include <rtm/quatf.h>
#include <rtm/vector4f.h>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
	struct pose_writer final : public acl::track_writer
	{
		std::vector<rtm::quatf> rotations;
		std::vector<rtm::vector4f> translations;
		std::vector<rtm::vector4f> scales;

		explicit pose_writer(uint32_t num_tracks)
			: rotations(num_tracks, rtm::quat_identity())
			, translations(num_tracks, rtm::vector_zero())
			, scales(num_tracks, rtm::vector_set(1.0F))
		{
		}

		void RTM_SIMD_CALL write_rotation(uint32_t track_index, rtm::quatf_arg0 rotation) { rotations[track_index] = rotation; }
		void RTM_SIMD_CALL write_translation(uint32_t track_index, rtm::vector4f_arg0 translation) { translations[track_index] = translation; }
		void RTM_SIMD_CALL write_scale(uint32_t track_index, rtm::vector4f_arg0 scale) { scales[track_index] = scale; }

		// Scalar tracks: the value goes in the translation slot
		void RTM_SIMD_CALL write_float1(uint32_t track_index, rtm::scalarf_arg0 value) { translations[track_index] = rtm::vector_set(rtm::scalar_cast(value)); }
		void RTM_SIMD_CALL write_float2(uint32_t track_index, rtm::vector4f_arg0 value) { translations[track_index] = value; }
		void RTM_SIMD_CALL write_float3(uint32_t track_index, rtm::vector4f_arg0 value) { translations[track_index] = value; }
		void RTM_SIMD_CALL write_float4(uint32_t track_index, rtm::vector4f_arg0 value) { translations[track_index] = value; }
		void RTM_SIMD_CALL write_vector4(uint32_t track_index, rtm::vector4f_arg0 value) { translations[track_index] = value; }
	};

	struct fnv1a64
	{
		uint64_t value = 0xcbf29ce484222325ULL;

		void add(float f)
		{
			uint32_t bits;
			std::memcpy(&bits, &f, sizeof(bits));
			for (int i = 0; i < 4; ++i)
			{
				value ^= (bits >> (i * 8)) & 0xFF;
				value *= 0x100000001b3ULL;
			}
		}

		// The components of a scalar track sample
		void add_scalar_track(const pose_writer& writer, uint32_t track_index, uint32_t num_components)
		{
			const rtm::vector4f value = writer.translations[track_index];
			const float components[4] = { rtm::vector_get_x(value), rtm::vector_get_y(value), rtm::vector_get_z(value), rtm::vector_get_w(value) };
			for (uint32_t component_index = 0; component_index < num_components; ++component_index)
				add(components[component_index]);
		}

		void add_track(const pose_writer& writer, uint32_t track_index)
		{
			const rtm::quatf rotation = writer.rotations[track_index];
			add(rtm::quat_get_x(rotation));
			add(rtm::quat_get_y(rotation));
			add(rtm::quat_get_z(rotation));
			add(rtm::quat_get_w(rotation));
			const rtm::vector4f translation = writer.translations[track_index];
			add(rtm::vector_get_x(translation));
			add(rtm::vector_get_y(translation));
			add(rtm::vector_get_z(translation));
			const rtm::vector4f scale = writer.scales[track_index];
			add(rtm::vector_get_x(scale));
			add(rtm::vector_get_y(scale));
			add(rtm::vector_get_z(scale));
		}
	};

	// 16-byte aligned copy of a compressed clip
	struct clip_buffer
	{
		std::vector<uint8_t> storage;
		acl::compressed_tracks* tracks = nullptr;
	};

	bool load_clip(const fs::path& path, clip_buffer& clip)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file)
			return false;
		std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
		// Same as acl_bench: the clip starts a page and has its own pages
		clip.storage.assign(bytes.size() + 8192, 0);
		uint8_t* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(clip.storage.data()) + 4095) & ~uintptr_t(4095));
		std::memcpy(aligned, bytes.data(), bytes.size());
		clip.tracks = reinterpret_cast<acl::compressed_tracks*>(aligned);
		return clip.tracks->is_valid(true).empty();
	}

	std::vector<fs::path> collect_clips(int argc, char** argv, int first_arg)
	{
		std::vector<fs::path> clips;
		for (int arg_index = first_arg; arg_index < argc; ++arg_index)
		{
			const fs::path path(argv[arg_index]);
			if (fs::is_directory(path))
			{
				std::vector<fs::path> dir_clips;
				for (const fs::directory_entry& entry : fs::directory_iterator(path))
					if (entry.path().extension() == ".acl")
						dir_clips.push_back(entry.path());
				std::sort(dir_clips.begin(), dir_clips.end());
				clips.insert(clips.end(), dir_clips.begin(), dir_clips.end());
			}
			else
				clips.push_back(path);
		}
		return clips;
	}

	// The sample times of a clip: every key frame and every midpoint between key frames.
	std::vector<float> dump_sample_times(const acl::compressed_tracks& tracks)
	{
		const uint32_t num_samples = tracks.get_num_samples_per_track();
		const float duration = tracks.get_duration();
		std::vector<float> times;
		if (num_samples <= 1)
		{
			times.push_back(0.0F);
			return times;
		}
		const uint32_t num_times = 2 * (num_samples - 1) + 1;
		for (uint32_t time_index = 0; time_index < num_times; ++time_index)
			times.push_back((float(time_index) / float(num_times - 1)) * duration);
		return times;
	}

	// The hashes of dump: of every pose at every sample time and rounding policy, and of every track decompressed
	// alone at every sample time.
	struct dump_hashes
	{
		uint64_t pose[4];	// One per rounding policy: none, floor, ceil, nearest
		uint64_t track;
	};

	template<class decompression_context_type>
	dump_hashes hash_decompression(decompression_context_type& context, const acl::compressed_tracks& tracks)
	{
		const acl::sample_rounding_policy policies[] = { acl::sample_rounding_policy::none, acl::sample_rounding_policy::floor,
			acl::sample_rounding_policy::ceil, acl::sample_rounding_policy::nearest };
		{
			const uint32_t num_tracks = tracks.get_num_tracks();
			const std::vector<float> times = dump_sample_times(tracks);
			const bool is_transform = acl::acl_impl::is_transform_track_type(tracks.get_track_type());
			const uint32_t num_scalar_components = is_transform ? 0 : acl::get_track_num_sample_elements(tracks.get_track_type());
			auto add_track = [&](fnv1a64& hash, const pose_writer& writer, uint32_t track_index)
			{
				if (is_transform)
					hash.add_track(writer, track_index);
				else
					hash.add_scalar_track(writer, track_index, num_scalar_components);
			};

			// One pose hash per rounding policy, to tell which policy differs
			fnv1a64 pose_hashes[4];
			pose_writer writer(num_tracks);
			for (int policy_index = 0; policy_index < 4; ++policy_index)
			{
				const acl::sample_rounding_policy policy = policies[policy_index];
				fnv1a64& pose_hash = pose_hashes[policy_index];
				for (float time : times)
				{
					context.seek(time, policy);
					context.decompress_tracks(writer);
					for (uint32_t track_index = 0; track_index < num_tracks; ++track_index)
						add_track(pose_hash, writer, track_index);
				}
			}

			fnv1a64 track_hash;
			pose_writer single_writer(num_tracks);
			for (float time : times)
			{
				context.seek(time, acl::sample_rounding_policy::none);
				for (uint32_t track_index = 0; track_index < num_tracks; ++track_index)
				{
					context.decompress_track(track_index, single_writer);
					add_track(track_hash, single_writer, track_index);
				}
			}

			return dump_hashes{ { pose_hashes[0].value, pose_hashes[1].value, pose_hashes[2].value, pose_hashes[3].value }, track_hash.value };
		}
	}

	template<class decompression_settings_type>
	int dump(const std::vector<fs::path>& clips)
	{
		for (const fs::path& path : clips)
		{
			clip_buffer clip;
			if (!load_clip(path, clip))
			{
				std::printf("%s invalid\n", path.stem().string().c_str());
				continue;
			}

			const acl::compressed_tracks& tracks = *clip.tracks;
			if (tracks.has_database() || !decompression_settings_type::is_track_type_supported(tracks.get_track_type()))
			{
				// Clips with a database are bound to it (see dump --db), and the settings select the track types
				std::printf("%s unsupported\n", path.stem().string().c_str());
				continue;
			}

			acl::decompression_context<decompression_settings_type> context;
			if (!context.initialize(tracks))
			{
				std::printf("%s unsupported\n", path.stem().string().c_str());
				continue;
			}

			const dump_hashes hashes = hash_decompression(context, tracks);
			std::printf("%s %016llx %016llx %016llx %016llx %016llx\n", path.stem().string().c_str(),
				(unsigned long long)hashes.pose[0], (unsigned long long)hashes.pose[1], (unsigned long long)hashes.pose[2],
				(unsigned long long)hashes.pose[3], (unsigned long long)hashes.track);
		}
		return 0;
	}

	// The settings of dump --db: every format and feature, and databases
	struct db_decompression_settings : public acl::decompression_settings
	{
		using database_settings_type = acl::debug_database_settings;
	};

	// The hashes of hash_decompression after a seek that forces the next one: the streamed tiers might have
	// changed since the last seek.
	dump_hashes hash_db_decompression(acl::decompression_context<db_decompression_settings>& context, const acl::compressed_tracks& tracks)
	{
		context.seek(-1.0F, acl::sample_rounding_policy::per_track);
		return hash_decompression(context, tracks);
	}

	// dump --db: builds a database from each clip (compressed with database support) and prints the hashes of the
	// built clip and database, then the hashes of dump with every tier inline, and streamed with nothing in,
	// the medium tier in, both tiers in, and the lowest tier only. A second database with 4 KB chunks is built, and its
	// tiers are streamed in one chunk at a time.
	// The hashes of its split database and of the databases without each tier follow.
	int dump_db(const std::vector<fs::path>& clips)
	{
		acl::ansi_allocator allocator;

		for (const fs::path& path : clips)
		{
			const std::string name = path.stem().string();
			clip_buffer clip;
			if (!load_clip(path, clip))
			{
				std::printf("%s invalid\n", name.c_str());
				continue;
			}

			const acl::compressed_tracks& tracks = *clip.tracks;
			if (!acl::acl_impl::is_transform_track_type(tracks.get_track_type()) || tracks.get_num_samples_per_track() == 0)
			{
				std::printf("%s unsupported\n", name.c_str());
				continue;
			}

			// Every tier holds keyframes
			acl::compression_database_settings settings;
			settings.medium_importance_tier_proportion = 0.3F;
			settings.low_importance_tier_proportion = 0.3F;

			const acl::compressed_tracks* input_tracks[1] = { &tracks };
			acl::compressed_tracks* db_tracks_list[1] = { nullptr };
			acl::compressed_database* db = nullptr;
			if (!acl::build_database(allocator, settings, &input_tracks[0], 1, db_tracks_list, db).empty())
			{
				std::printf("%s unsupported\n", name.c_str());
				continue;
			}
			const acl::compressed_tracks& db_tracks = *db_tracks_list[0];

			std::vector<dump_hashes> hashes;

			// Every tier inline
			{
				acl::database_context<acl::debug_database_settings> db_context;
				acl::decompression_context<db_decompression_settings> context;
				if (!db_context.initialize(allocator, *db) || !context.initialize(db_tracks, db_context))
				{
					std::fprintf(stderr, "%s: cannot initialize the database context\n", name.c_str());
					return 1;
				}
				hashes.push_back(hash_db_decompression(context, db_tracks));
			}

			// Streamed
			acl::compressed_database* split_db = nullptr;
			uint8_t* bulk_data_medium = nullptr;
			uint8_t* bulk_data_low = nullptr;
			if (!acl::split_database_bulk_data(allocator, *db, split_db, bulk_data_medium, bulk_data_low).empty())
			{
				std::fprintf(stderr, "%s: cannot split the database\n", name.c_str());
				return 1;
			}
			{
				acl::debug_database_streamer medium_streamer(allocator, bulk_data_medium, split_db->get_bulk_data_size(acl::quality_tier::medium_importance));
				acl::debug_database_streamer low_streamer(allocator, bulk_data_low, split_db->get_bulk_data_size(acl::quality_tier::lowest_importance));
				acl::database_context<acl::debug_database_settings> db_context;
				acl::decompression_context<db_decompression_settings> context;
				if (!db_context.initialize(allocator, *split_db, medium_streamer, low_streamer) || !context.initialize(db_tracks, db_context))
				{
					std::fprintf(stderr, "%s: cannot initialize the database context\n", name.c_str());
					return 1;
				}
				hashes.push_back(hash_db_decompression(context, db_tracks));
				(void)db_context.stream_in(acl::quality_tier::medium_importance);
				hashes.push_back(hash_db_decompression(context, db_tracks));
				(void)db_context.stream_in(acl::quality_tier::lowest_importance);
				hashes.push_back(hash_db_decompression(context, db_tracks));
				(void)db_context.stream_out(acl::quality_tier::medium_importance);
				hashes.push_back(hash_db_decompression(context, db_tracks));
			}

			// Small chunks: the tiers span several chunks, streamed in one chunk at a time
			acl::compression_database_settings small_settings = settings;
			small_settings.max_chunk_size = 4 * 1024;
			acl::compressed_tracks* small_tracks_list[1] = { nullptr };
			acl::compressed_database* small_db = nullptr;
			acl::compressed_database* small_split_db = nullptr;
			uint8_t* small_bulk_data_medium = nullptr;
			uint8_t* small_bulk_data_low = nullptr;
			if (!acl::build_database(allocator, small_settings, &input_tracks[0], 1, small_tracks_list, small_db).empty()
				|| !acl::split_database_bulk_data(allocator, *small_db, small_split_db, small_bulk_data_medium, small_bulk_data_low).empty())
			{
				std::fprintf(stderr, "%s: cannot build the database\n", name.c_str());
				return 1;
			}
			{
				const acl::compressed_tracks& small_tracks = *small_tracks_list[0];
				acl::debug_database_streamer medium_streamer(allocator, small_bulk_data_medium, small_split_db->get_bulk_data_size(acl::quality_tier::medium_importance));
				acl::debug_database_streamer low_streamer(allocator, small_bulk_data_low, small_split_db->get_bulk_data_size(acl::quality_tier::lowest_importance));
				acl::database_context<acl::debug_database_settings> db_context;
				acl::decompression_context<db_decompression_settings> context;
				if (!db_context.initialize(allocator, *small_split_db, medium_streamer, low_streamer) || !context.initialize(small_tracks, db_context))
				{
					std::fprintf(stderr, "%s: cannot initialize the database context\n", name.c_str());
					return 1;
				}
				(void)db_context.stream_in(acl::quality_tier::medium_importance, 1);
				hashes.push_back(hash_db_decompression(context, small_tracks));
				(void)db_context.stream_in(acl::quality_tier::lowest_importance, 1);
				hashes.push_back(hash_db_decompression(context, small_tracks));
			}

			std::printf("%s %08x %08x %08x %u %u", name.c_str(), db_tracks.get_hash(), db->get_hash(), small_db->get_hash(),
				small_db->get_num_chunks(acl::quality_tier::medium_importance), small_db->get_num_chunks(acl::quality_tier::lowest_importance));
			// The split and stripped databases of the 4 KB chunk database, - for an empty tier
			std::printf(" %08x", small_split_db->get_hash());
			for (const acl::quality_tier tier : { acl::quality_tier::medium_importance, acl::quality_tier::lowest_importance })
			{
				acl::compressed_database* stripped_db = nullptr;
				if (acl::strip_database_quality_tier(allocator, *small_db, tier, stripped_db).empty())
				{
					std::printf(" %08x", stripped_db->get_hash());
					allocator.deallocate(stripped_db, stripped_db->get_size());
				}
				else
					std::printf(" -");
			}
			for (const dump_hashes& hash : hashes)
				std::printf(" %016llx %016llx %016llx %016llx %016llx", (unsigned long long)hash.pose[0], (unsigned long long)hash.pose[1],
					(unsigned long long)hash.pose[2], (unsigned long long)hash.pose[3], (unsigned long long)hash.track);
			std::printf("\n");

			allocator.deallocate(small_bulk_data_medium, small_split_db->get_bulk_data_size(acl::quality_tier::medium_importance));
			allocator.deallocate(small_bulk_data_low, small_split_db->get_bulk_data_size(acl::quality_tier::lowest_importance));
			allocator.deallocate(small_split_db, small_split_db->get_size());
			allocator.deallocate(small_tracks_list[0], small_tracks_list[0]->get_size());
			allocator.deallocate(small_db, small_db->get_size());
			allocator.deallocate(bulk_data_medium, split_db->get_bulk_data_size(acl::quality_tier::medium_importance));
			allocator.deallocate(bulk_data_low, split_db->get_bulk_data_size(acl::quality_tier::lowest_importance));
			allocator.deallocate(split_db, split_db->get_size());
			allocator.deallocate(db_tracks_list[0], db_tracks_list[0]->get_size());
			allocator.deallocate(db, db->get_size());
		}
		return 0;
	}

	// Same as acl_bench: a small LCG so both tools shuffle the sample times the same way.
	struct lcg
	{
		uint64_t state;
		uint32_t next() { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return uint32_t(state >> 33); }
	};

	constexpr uint32_t k_num_bench_samples = 100;
	constexpr uint32_t k_num_warm_passes = 50;
	constexpr size_t k_flush_buffer_size = 32 * 1024 * 1024;

	std::vector<float> bench_sample_times(float duration, int order)
	{
		std::vector<float> times(k_num_bench_samples);
		for (uint32_t sample_index = 0; sample_index < k_num_bench_samples; ++sample_index)
			times[sample_index] = rtm::scalar_clamp(float(sample_index) / float(k_num_bench_samples - 1), 0.0F, 1.0F) * duration;
		if (order == 1)
			std::reverse(times.begin(), times.end());
		else if (order == 2)
		{
			lcg rng{ 0x5eed };
			for (uint32_t index = k_num_bench_samples - 1; index > 0; --index)
				std::swap(times[index], times[rng.next() % (index + 1)]);
		}
		return times;
	}

	// Same as acl_bench: serialized rdtsc, converted to nanoseconds with a calibrated frequency
	uint64_t read_tsc()
	{
#if defined(_M_X64) || defined(__x86_64__)
		_mm_lfence();
		const uint64_t tsc = __rdtsc();
		_mm_lfence();
		return tsc;
#elif defined(__aarch64__)
		uint64_t ticks;
		asm volatile("isb" ::: "memory");
		asm volatile("mrs %0, cntvct_el0" : "=r"(ticks));
		asm volatile("isb" ::: "memory");
		return ticks;
#else
		return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
	}

	double calibrate_ns_per_tick()
	{
		const auto start_time = std::chrono::steady_clock::now();
		const uint64_t start_tsc = read_tsc();
		while (std::chrono::steady_clock::now() - start_time < std::chrono::milliseconds(200)) {}
		const uint64_t end_tsc = read_tsc();
		const double elapsed_ns = double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start_time).count());
		return elapsed_ns / double(end_tsc - start_tsc);
	}

	// Same as acl_bench: writes one byte per cache line, with plain stores
	void flush_cpu_cache(std::vector<uint8_t>& flush_buffer, uint8_t value)
	{
		volatile uint8_t* buffer = flush_buffer.data();
		for (size_t offset = 0; offset < flush_buffer.size(); offset += 64)
			buffer[offset] = value;
	}

	double median(std::vector<double> values)
	{
		std::sort(values.begin(), values.end());
		const size_t mid = values.size() / 2;
		return values.size() % 2 != 0 ? values[mid] : (values[mid - 1] + values[mid]) * 0.5;
	}

	// Same as acl_bench: each context gets its own pages, so warming one never warms the other
	template<class bench_context_t>
	struct alignas(4096) isolated_context
	{
		bench_context_t value;
	};

	// Prints the decompression times of a clip. The default settings of its track type: the transform settings do
	// not check the track type in release builds, and crash on scalar tracks.
	template<class decompression_settings_type>
	void bench_clip(const fs::path& path, const clip_buffer& clip, bool cold, double ns_per_tick, std::vector<uint8_t>& flush_buffer, uint8_t& flush_value, volatile float& sink)
	{
		using bench_context_t = acl::decompression_context<decompression_settings_type>;

		// ACL_BENCH_SEEK_ONLY=1: time only the seek of the cold measurements (investigation aid)
		const bool seek_only = std::getenv("ACL_BENCH_SEEK_ONLY") != nullptr;
		// ACL_BENCH_DECOMPRESS_ONLY=1: seek before the flush, time only decompress_tracks (investigation aid)
		const bool decompress_only = std::getenv("ACL_BENCH_DECOMPRESS_ONLY") != nullptr;

		const acl::compressed_tracks& tracks = *clip.tracks;
		std::unique_ptr<isolated_context<bench_context_t>> context_storage = std::make_unique<isolated_context<bench_context_t>>();
		bench_context_t& context = context_storage->value;
		if (!context.initialize(tracks))
			return;

		// A second copy of the clip warms up the code cache and the output pose after each flush,
		// as the ACL benchmark does: only the data of the measured clip is cold
		clip_buffer warm_clip;
		load_clip(path, warm_clip);
		std::unique_ptr<isolated_context<bench_context_t>> warm_context_storage = std::make_unique<isolated_context<bench_context_t>>();
		bench_context_t& warm_context = warm_context_storage->value;
		warm_context.initialize(*warm_clip.tracks);

		pose_writer writer(tracks.get_num_tracks());
		const float duration = tracks.get_duration();

		std::printf("%s", path.stem().string().c_str());
		for (int order = 0; order < 3; ++order)
		{
			const std::vector<float> times = bench_sample_times(duration, order);
			std::vector<double> samples;

			if (cold)
			{
				for (float time : times)
				{
					if (decompress_only)
						context.seek(time, acl::sample_rounding_policy::none);
					flush_cpu_cache(flush_buffer, flush_value++);
					warm_context.seek(time, acl::sample_rounding_policy::none);
					warm_context.decompress_tracks(writer);

					const uint64_t start = read_tsc();
					context.seek(time, acl::sample_rounding_policy::none);
					if (seek_only)
					{
						samples.push_back(double(read_tsc() - start) * ns_per_tick);
						context.decompress_tracks(writer);
					}
					else
					{
						context.decompress_tracks(writer);
						samples.push_back(double(read_tsc() - start) * ns_per_tick);
					}
					sink = sink + rtm::quat_get_x(writer.rotations[0]) + rtm::vector_get_x(writer.translations[0]);
				}
			}
			else
			{
				// Warm up the caches
				for (float time : times)
				{
					context.seek(time, acl::sample_rounding_policy::none);
					context.decompress_tracks(writer);
				}

				for (uint32_t pass = 0; pass < k_num_warm_passes; ++pass)
				{
					const uint64_t start = read_tsc();
					for (float time : times)
					{
						context.seek(time, acl::sample_rounding_policy::none);
						context.decompress_tracks(writer);
					}
					samples.push_back(double(read_tsc() - start) * ns_per_tick / double(k_num_bench_samples));
					sink = sink + rtm::quat_get_x(writer.rotations[0]) + rtm::vector_get_x(writer.translations[0]);
				}
			}

			std::printf(" %.1f", median(samples));
		}
		std::printf("\n");
		std::fflush(stdout);
	}

	int bench(const std::vector<fs::path>& clips, bool cold)
	{
		std::vector<uint8_t> flush_buffer(cold ? k_flush_buffer_size : 0);
		uint8_t flush_value = 1;
		volatile float sink = 0.0F;
		const double ns_per_tick = calibrate_ns_per_tick();

		for (const fs::path& path : clips)
		{
			clip_buffer clip;
			if (!load_clip(path, clip))
				continue;

			if (acl::acl_impl::is_transform_track_type(clip.tracks->get_track_type()))
				bench_clip<acl::default_transform_decompression_settings>(path, clip, cold, ns_per_tick, flush_buffer, flush_value, sink);
			else
				bench_clip<acl::default_scalar_decompression_settings>(path, clip, cold, ns_per_tick, flush_buffer, flush_value, sink);
		}
		return sink == 12345.0F ? 1 : 0;
	}

	// Hashes what the clip reader read: the settings, the descriptions and every sample
	struct raw_hasher
	{
		fnv1a64 hash;

		void add_u32(uint32_t v) { float f; std::memcpy(&f, &v, sizeof(f)); hash.add(f); }
		void add_vector3(rtm::vector4f_arg0 v) { hash.add(rtm::vector_get_x(v)); hash.add(rtm::vector_get_y(v)); hash.add(rtm::vector_get_z(v)); }
		void add_quat(rtm::quatf_arg0 q) { hash.add(rtm::quat_get_x(q)); hash.add(rtm::quat_get_y(q)); hash.add(rtm::quat_get_z(q)); hash.add(rtm::quat_get_w(q)); }
		void add_floats(const void* data, uint32_t count) { const float* f = static_cast<const float*>(data); for (uint32_t i = 0; i < count; ++i) hash.add(f[i]); }

		void add_settings(bool has_settings, const acl::compression_settings& settings)
		{
			add_u32(has_settings ? 1 : 0);
			if (!has_settings)
				return;
			add_u32(uint32_t(settings.level));
			add_u32(uint32_t(settings.rotation_format));
			add_u32(uint32_t(settings.translation_format));
			add_u32(uint32_t(settings.scale_format));
			add_u32(uint32_t(settings.scalar_format));
		}

		void add_track_list(const acl::track_array& list)
		{
			add_u32(list.get_num_tracks());
			add_u32(uint32_t(list.get_transform_space()));
			hash.add(list.get_playback_scale());
			for (const acl::track& track : list)
			{
				add_u32(uint32_t(track.get_type()));
				add_u32(uint32_t(track.get_interpolator()));
				add_u32(track.get_num_samples());
				hash.add(track.get_num_samples() != 0 ? track.get_sample_rate() : 0.0F);
				if (acl::acl_impl::is_transform_track_type(track.get_type()))
				{
					const acl::track_desc_transformf& desc = track.get_description<acl::track_desc_transformf>();
					add_u32(desc.output_index);
					add_u32(desc.parent_index);
					hash.add(desc.precision);
					hash.add(desc.shell_distance);
					add_quat(desc.default_value.rotation);
					add_vector3(desc.default_value.translation);
					add_vector3(desc.default_value.scale);
				}
				else
				{
					const acl::track_desc_scalarf& desc = track.get_description<acl::track_desc_scalarf>();
					add_u32(desc.output_index);
					hash.add(desc.precision);
				}
				const uint32_t num_components = acl::get_track_num_sample_elements(track.get_type());
				for (uint32_t sample_index = 0; sample_index < track.get_num_samples(); ++sample_index)
				{
					const uint8_t* sample = static_cast<const uint8_t*>(track[sample_index]);
					switch (track.get_type())
					{
					case acl::track_type8::vqvf:
					{
						const rtm::vqvf& v = *reinterpret_cast<const rtm::vqvf*>(sample);
						add_quat(v.rotation); add_vector3(v.translation); add_vector3(v.scale);
						break;
					}
					case acl::track_type8::vqf:
					{
						const rtm::vqf& v = *reinterpret_cast<const rtm::vqf*>(sample);
						add_quat(v.rotation); add_vector3(v.translation);
						break;
					}
					case acl::track_type8::vqsf:
					{
						const rtm::vqsf& v = *reinterpret_cast<const rtm::vqsf*>(sample);
						add_quat(v.rotation); add_floats(&v.translation_scale, 4);
						break;
					}
					default:
						if (track.get_interpolator() == acl::track_interpolator_t::extended)
						{
							add_u32(uint32_t(*reinterpret_cast<const acl::sample_interpolator_t*>(sample)));
							const size_t value_offset = track.get_type() == acl::track_type8::vector4f ? 16 : 4;
							add_floats(sample + value_offset, num_components);
						}
						else
							add_floats(sample, num_components);
						break;
					}
				}
			}
		}
	};

	std::vector<fs::path> collect_files(int argc, char** argv, int first_arg, const char* extension)
	{
		std::vector<fs::path> files;
		for (int arg_index = first_arg; arg_index < argc; ++arg_index)
		{
			const fs::path path(argv[arg_index]);
			if (fs::is_directory(path))
			{
				std::vector<fs::path> dir_files;
				for (const fs::directory_entry& entry : fs::directory_iterator(path))
					if (entry.path().string().size() > std::strlen(extension) && entry.path().string().compare(entry.path().string().size() - std::strlen(extension), std::strlen(extension), extension) == 0)
						dir_files.push_back(entry.path());
				std::sort(dir_files.begin(), dir_files.end());
				files.insert(files.end(), dir_files.begin(), dir_files.end());
			}
			else
				files.push_back(path);
		}
		return files;
	}

	// read_raw: reads SJSON raw clips and track lists, prints a hash of what was read
	int read_raw(const std::vector<fs::path>& files)
	{
		acl::ansi_allocator allocator;
		for (const fs::path& path : files)
		{
			std::ifstream file(path, std::ios::binary);
			std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
			acl::clip_reader reader(allocator, bytes.data(), bytes.size());
			const std::string name = path.filename().string();
			raw_hasher hasher;
			bool ok = false;
			const acl::sjson_file_type type = reader.get_file_type();
			if (type == acl::sjson_file_type::raw_clip)
			{
				acl::sjson_raw_clip clip;
				ok = reader.read_raw_clip(clip);
				if (ok)
				{
					hasher.add_settings(clip.has_settings, clip.settings);
					hasher.add_u32(uint32_t(clip.additive_format));
					hasher.add_track_list(clip.track_list);
					hasher.add_track_list(clip.additive_base_track_list);
				}
			}
			else if (type == acl::sjson_file_type::raw_track_list)
			{
				acl::sjson_raw_track_list list;
				ok = reader.read_raw_track_list(list);
				if (ok)
				{
					hasher.add_settings(list.has_settings, list.settings);
					hasher.add_track_list(list.track_list);
				}
			}
			if (ok)
				std::printf("%s ok %016llx\n", name.c_str(), static_cast<unsigned long long>(hasher.hash.value));
			else
			{
				const acl::clip_reader_error error = reader.get_error();
				std::printf("%s error %u %u %u\n", name.c_str(), error.error, error.line, error.column);
			}
		}
		return 0;
	}

	// convert: converts compressed clips back to raw tracks, prints a hash of the raw tracks
	int convert(const std::vector<fs::path>& clips)
	{
		acl::ansi_allocator allocator;
		for (const fs::path& path : clips)
		{
			clip_buffer clip;
			const std::string name = path.filename().string();
			if (!load_clip(path, clip))
			{
				std::printf("%s invalid\n", name.c_str());
				continue;
			}
			acl::track_array track_list;
			const acl::error_result result = acl::convert_track_list(allocator, *clip.tracks, track_list);
			if (result.any())
			{
				std::printf("%s error %s\n", name.c_str(), result.c_str());
				continue;
			}
			raw_hasher hasher;
			hasher.add_track_list(track_list);
			std::printf("%s ok %016llx\n", name.c_str(), static_cast<unsigned long long>(hasher.hash.value));
		}
		return 0;
	}

	// Loads raw tracks from a compressed clip (.acl) or an sjson clip or track list
	bool load_raw_tracks(acl::iallocator& allocator, const fs::path& path, acl::track_array& out_tracks)
	{
		if (path.extension() == ".acl")
		{
			clip_buffer clip;
			if (!load_clip(path, clip))
				return false;
			return acl::convert_track_list(allocator, *clip.tracks, out_tracks).empty();
		}
		std::ifstream file(path, std::ios::binary);
		std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
		acl::clip_reader reader(allocator, bytes.data(), bytes.size());
		const acl::sjson_file_type type = reader.get_file_type();
		if (type == acl::sjson_file_type::raw_clip)
		{
			acl::sjson_raw_clip clip;
			if (!reader.read_raw_clip(clip))
				return false;
			out_tracks = std::move(clip.track_list);
			return true;
		}
		if (type == acl::sjson_file_type::raw_track_list)
		{
			acl::sjson_raw_track_list list;
			if (!reader.read_raw_track_list(list))
				return false;
			out_tracks = std::move(list.track_list);
			return true;
		}
		return false;
	}

	// An sjson stream writer into memory: the bytes of the clip writer, without the text mode
	// translation of the C runtime (on Windows, fopen "w" writes each "\r\n" as "\r\r\n")
	struct string_stream_writer final : public sjson::StreamWriter
	{
		std::string text;

		virtual void write(const void* buffer, size_t buffer_size) override
		{
			text.append(static_cast<const char*>(buffer), buffer_size);
		}
	};

	// write_raw <out dir or -> <inputs>: reads raw tracks (with the settings of sjson files) and writes
	// them as an sjson track list with the steps of acl::write_track_list, prints the size and an FNV-1a
	// hash of the text and writes it to <out dir>/<name> (.sjson appended when it is not .acl.sjson)
	int write_raw(const char* out_dir, const std::vector<fs::path>& files)
	{
		acl::ansi_allocator allocator;
		for (const fs::path& path : files)
		{
			const std::string name = path.filename().string();
			acl::track_array tracks;
			acl::compression_settings settings;
			bool has_settings = false;
			bool ok = false;
			if (path.extension() == ".acl")
				ok = load_raw_tracks(allocator, path, tracks);
			else
			{
				std::ifstream file(path, std::ios::binary);
				std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
				acl::clip_reader reader(allocator, bytes.data(), bytes.size());
				const acl::sjson_file_type type = reader.get_file_type();
				if (type == acl::sjson_file_type::raw_clip)
				{
					acl::sjson_raw_clip clip;
					ok = reader.read_raw_clip(clip);
					if (ok)
					{
						tracks = std::move(clip.track_list);
						settings = clip.settings;
						has_settings = clip.has_settings;
					}
				}
				else if (type == acl::sjson_file_type::raw_track_list)
				{
					acl::sjson_raw_track_list list;
					ok = reader.read_raw_track_list(list);
					if (ok)
					{
						tracks = std::move(list.track_list);
						settings = list.settings;
						has_settings = list.has_settings;
					}
				}
			}
			if (!ok)
			{
				std::printf("%s invalid\n", name.c_str());
				continue;
			}

			string_stream_writer stream_writer;
			sjson::Writer writer(stream_writer);
			acl::acl_impl::write_sjson_header(tracks, writer);
			if (has_settings)
				acl::acl_impl::write_sjson_settings(settings, writer);
			acl::acl_impl::write_sjson_tracks(tracks, writer);

			uint64_t hash = 0xcbf29ce484222325ULL;
			for (const char c : stream_writer.text)
			{
				hash ^= uint8_t(c);
				hash *= 0x100000001b3ULL;
			}
			std::printf("%s ok %zu %016llx\n", name.c_str(), stream_writer.text.size(), static_cast<unsigned long long>(hash));
			if (std::strcmp(out_dir, "-") != 0)
			{
				const bool is_acl_sjson = name.size() >= 10 && name.compare(name.size() - 10, 10, ".acl.sjson") == 0;
				std::ofstream file(fs::path(out_dir) / (is_acl_sjson ? name : name + ".sjson"), std::ios::binary);
				file.write(stream_writer.text.data(), std::streamsize(stream_writer.text.size()));
			}
		}
		return 0;
	}

	// compress <raw|default|metadata> <out dir or -> <inputs>: compresses raw tracks, prints the size
	// and hash of the output and writes it to <out dir>/<name>.bin
	int compress(const char* mode, const char* out_dir, const std::vector<fs::path>& files)
	{
		acl::ansi_allocator allocator;
		acl::compression_settings settings = std::strcmp(mode, "raw") == 0 ? acl::get_raw_compression_settings() : acl::get_default_compression_settings();
		if (std::strcmp(mode, "nostrip") == 0)
			settings.keyframe_stripping.strip_trivial = false;
		if (std::strcmp(mode, "metadata") == 0)
		{
			settings.metadata.include_track_list_name = true;
			settings.metadata.include_track_names = true;
			settings.metadata.include_parent_track_indices = true;
			settings.metadata.include_track_descriptions = true;
			settings.metadata.include_contributing_error = true;
		}
		for (const fs::path& path : files)
		{
			const std::string name = path.filename().string();
			acl::track_array tracks;
			if (!load_raw_tracks(allocator, path, tracks))
			{
				std::printf("%s invalid\n", name.c_str());
				continue;
			}
			acl::compressed_tracks* out = nullptr;
			acl::output_stats stats;
			const acl::error_result result = std::strcmp(mode, "raw") == 0
				? acl::convert_track_list(allocator, tracks, out)
				: acl::compress_track_list(allocator, tracks, settings, out, stats);
			if (result.any())
			{
				std::printf("%s error %s\n", name.c_str(), result.c_str());
				continue;
			}
			std::printf("%s ok %u %08x\n", name.c_str(), out->get_size(), out->get_hash());
			if (std::strcmp(out_dir, "-") != 0)
			{
				std::ofstream file(fs::path(out_dir) / (name + ".bin"), std::ios::binary);
				file.write(reinterpret_cast<const char*>(out), out->get_size());
			}
			allocator.deallocate(out, out->get_size());
		}
		return 0;
	}
}

int main(int argc, char** argv)
{
	if (argc >= 3 && std::strcmp(argv[1], "dump") == 0)
	{
		// --all: the settings that support every format and feature, instead of the defaults
		// --db: builds a database from each clip, see dump_db
		if (std::strcmp(argv[2], "--db") == 0)
			return dump_db(collect_clips(argc, argv, 3));
		if (std::strcmp(argv[2], "--all") == 0)
			return dump<acl::decompression_settings>(collect_clips(argc, argv, 3));
		return dump<acl::default_transform_decompression_settings>(collect_clips(argc, argv, 2));
	}

	if (argc >= 3 && std::strcmp(argv[1], "bench") == 0)
	{
		const bool cold = std::strcmp(argv[2], "--cold") == 0;
		return bench(collect_clips(argc, argv, cold ? 3 : 2), cold);
	}

	if (argc >= 5 && std::strcmp(argv[1], "compress") == 0)
	{
		std::vector<fs::path> files = collect_files(argc, argv, 4, ".acl");
		for (const fs::path& path : collect_files(argc, argv, 4, ".sjson"))
			if (fs::is_directory(path) == false && std::find(files.begin(), files.end(), path) == files.end())
				files.push_back(path);
		return compress(argv[2], argv[3], files);
	}

	if (argc >= 3 && std::strcmp(argv[1], "convert") == 0)
		return convert(collect_clips(argc, argv, 2));

	if (argc >= 3 && std::strcmp(argv[1], "read_raw") == 0)
		return read_raw(collect_files(argc, argv, 2, ".sjson"));

	if (argc >= 4 && std::strcmp(argv[1], "write_raw") == 0)
	{
		std::vector<fs::path> files = collect_files(argc, argv, 3, ".acl");
		for (const fs::path& path : collect_files(argc, argv, 3, ".sjson"))
			if (fs::is_directory(path) == false && std::find(files.begin(), files.end(), path) == files.end())
				files.push_back(path);
		return write_raw(argv[2], files);
	}

	std::fprintf(stderr, "usage: acl_cpp_reference dump [--all] | bench [--cold] <clip.acl | dir>... | read_raw <file.sjson | dir>... | write_raw <out dir | -> <inputs>...\n");
	return 2;
}
