// Keep QNN graphs resident and execute the Code Predictor with real code/KV handoffs.
#include <QnnInterface.h>
#include <System/QnnSystemInterface.h>
#include <HTP/QnnHtpGraph.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t kWidth = 1024;
constexpr size_t kVocab = 2048;
constexpr size_t kSteps = 15;

double micros(Clock::duration value) {
    return std::chrono::duration<double, std::micro>(value).count();
}

void check(Qnn_ErrorHandle_t status, const std::string& action) {
    if (status != QNN_SUCCESS) {
        throw std::runtime_error(action + ": QNN status " + std::to_string(status));
    }
}

std::vector<float> readFloats(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(float) != 0) {
        throw std::runtime_error("Invalid or missing FP32 data: " + path);
    }
    std::vector<float> values(static_cast<size_t>(bytes) / sizeof(float));
    if (!file.seekg(0).read(reinterpret_cast<char*>(values.data()), bytes)) {
        throw std::runtime_error("Could not read " + path);
    }
    return values;
}

struct Runtime {
    void* library = nullptr;
    const QnnInterface_t* provider = nullptr;
    QNN_INTERFACE_VER_TYPE api{};
    QNN_SYSTEM_INTERFACE_VER_TYPE system{};
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;

    void open() {
        library = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
        if (!library) throw std::runtime_error(dlerror());
        auto getProviders = reinterpret_cast<decltype(&QnnInterface_getProviders)>(
            dlsym(library, "QnnInterface_getProviders"));
        if (!getProviders) throw std::runtime_error(dlerror());
        const QnnInterface_t** providers = nullptr;
        uint32_t count = 0;
        check(getProviders(&providers, &count), "Get HTP providers");
        for (uint32_t i = 0; i < count; ++i) {
            auto version = providers[i]->apiVersion.coreApiVersion;
            if (version.major == QNN_API_VERSION_MAJOR && version.minor >= QNN_API_VERSION_MINOR) {
                provider = providers[i];
                break;
            }
        }
        if (!provider) throw std::runtime_error("No compatible QNN HTP provider");
        api = provider->QNN_INTERFACE_VER_NAME;
        const QnnSystemInterface_t** systems = nullptr;
        check(QnnSystemInterface_getProviders(&systems, &count), "Get QNN System providers");
        for (uint32_t i = 0; i < count; ++i) {
            const auto version = systems[i]->systemApiVersion;
            if (version.major == QNN_SYSTEM_API_VERSION_MAJOR &&
                version.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
                system = systems[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
                break;
            }
        }
        if (!system.systemDlcCreateFromFile || !system.systemDlcComposeGraphs || !system.systemDlcFree) {
            throw std::runtime_error("No compatible QNN System DLC interface");
        }
        check(api.backendCreate(nullptr, nullptr, &backend), "Create HTP backend");
        check(api.deviceCreate(nullptr, nullptr, &device), "Create HTP device");
    }

    ~Runtime() {
        if (device) api.deviceFree(device);
        if (backend) api.backendFree(backend);
        if (library) dlclose(library);
    }
};

struct TensorBuffer {
    std::string name;
    size_t count;
    Qnn_DataType_t type;
    Qnn_ScaleOffset_t encoding{};
    std::vector<uint32_t> storage;

    template <typename Tensor>
    explicit TensorBuffer(Tensor& tensor)
        : name(tensor.name),
          count(tensor.rank == 0 ? 1 : std::accumulate(tensor.dimensions, tensor.dimensions + tensor.rank,
                                                       size_t{1}, std::multiplies<size_t>())),
          type(tensor.dataType) {
        size_t bytes = count * sizeof(uint32_t);
        if (type == QNN_DATATYPE_UFIXED_POINT_16) {
            if (tensor.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
                throw std::runtime_error("Expected per-tensor encoding: " + name);
            }
            encoding = tensor.quantizeParams.scaleOffsetEncoding;
            if (encoding.scale <= 0 || !std::isfinite(encoding.scale)) {
                throw std::runtime_error("Invalid quantization scale: " + name);
            }
            bytes = count * sizeof(uint16_t);
        } else if (type != QNN_DATATYPE_FLOAT_32 && type != QNN_DATATYPE_INT_32 &&
                   type != QNN_DATATYPE_UINT_32) {
            throw std::runtime_error("Unsupported QNN I/O type for " + name + ": " + std::to_string(type));
        }
        if (bytes == 0 || bytes > UINT32_MAX) throw std::runtime_error("Invalid tensor size: " + name);
        storage.resize((bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
        tensor.memType = QNN_TENSORMEMTYPE_RAW;
        tensor.clientBuf = {storage.data(), static_cast<uint32_t>(bytes)};
    }

    void write(const float* source, size_t size) {
        if (size != count) throw std::runtime_error("Wrong input size for " + name);
        if (type == QNN_DATATYPE_FLOAT_32) {
            std::memcpy(storage.data(), source, size * sizeof(float));
            return;
        }
        if (type != QNN_DATATYPE_UFIXED_POINT_16) {
            throw std::runtime_error("Expected FP32 or UFIXED16 input: " + name);
        }
        auto* bytes = reinterpret_cast<unsigned char*>(storage.data());
        for (size_t i = 0; i < count; ++i) {
            auto packed = quantize(source[i]);
            std::memcpy(bytes + i * sizeof(packed), &packed, sizeof(packed));
        }
    }

    uint16_t quantize(float value) const {
        float code = std::round(value / encoding.scale - encoding.offset);
        return static_cast<uint16_t>(std::clamp(code, 0.0f, 65535.0f));
    }

    float dequantize(uint16_t code) const {
        return (static_cast<int32_t>(code) + encoding.offset) * encoding.scale;
    }

    void read(std::vector<float>& result) const {
        result.resize(count);
        const auto* bytes = reinterpret_cast<const unsigned char*>(storage.data());
        if (type == QNN_DATATYPE_FLOAT_32) {
            std::memcpy(result.data(), bytes, count * sizeof(float));
        } else if (type == QNN_DATATYPE_UFIXED_POINT_16) {
            for (size_t i = 0; i < count; ++i) {
                uint16_t code;
                std::memcpy(&code, bytes + i * sizeof(code), sizeof(code));
                result[i] = dequantize(code);
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                result[i] = type == QNN_DATATYPE_INT_32 ? static_cast<int32_t>(storage[i]) :
                            static_cast<float>(storage[i]);
            }
        }
    }
};

class KvHandoff {
    const TensorBuffer& source;
    TensorBuffer& destination;
    bool directCopy = false;
    std::vector<uint16_t> table;
    std::vector<float> scratch;

public:
    KvHandoff(const TensorBuffer& source, TensorBuffer& destination, bool lookup)
        : source(source), destination(destination) {
        if (source.count != destination.count) throw std::runtime_error("KV boundary shape mismatch");
        if (lookup && source.type == QNN_DATATYPE_UFIXED_POINT_16 &&
            destination.type == QNN_DATATYPE_UFIXED_POINT_16) {
            directCopy = source.encoding.scale == destination.encoding.scale &&
                         source.encoding.offset == destination.encoding.offset;
            if (directCopy) {
                // The scale cancels algebraically. Check it also cancels in
                // the actual FP32 bridge before bypassing any conversions.
                for (uint32_t code = 0; code < 65536; ++code) {
                    if (destination.quantize(source.dequantize(code)) != code) {
                        directCopy = false;
                        break;
                    }
                }
            }
            if (!directCopy) {
                table.resize(65536);
                for (uint32_t code = 0; code < table.size(); ++code) {
                    table[code] = destination.quantize(source.dequantize(code));
                }
            }
        } else {
            scratch.reserve(source.count);
        }
    }

    void copy() {
        if (directCopy) {
            std::memcpy(destination.storage.data(), source.storage.data(), source.count * sizeof(uint16_t));
        } else if (table.empty()) {
            source.read(scratch);
            destination.write(scratch.data(), scratch.size());
        } else {
            const auto* from = reinterpret_cast<const unsigned char*>(source.storage.data());
            auto* to = reinterpret_cast<unsigned char*>(destination.storage.data());
            for (size_t i = 0; i < source.count; ++i) {
                uint16_t code;
                std::memcpy(&code, from + i * sizeof(code), sizeof(code));
                std::memcpy(to + i * sizeof(code), &table[code], sizeof(code));
            }
        }
    }
};

struct GraphOptions {
    int optimization = 0;
    uint32_t vtcmMb = 0;
    uint64_t hvxThreads = 0;
    bool pinWeights = false;
};

unsigned envSetting(const char* name) {
    const auto* value = std::getenv(name);
    return value ? static_cast<unsigned>(std::stoul(value)) : 0;
}

struct Stage {
    Runtime& runtime;
    QnnSystemDlc_Handle_t dlc = nullptr;
    QnnSystemContext_Handle_t binaryMetadata = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    std::vector<char> binary;
    std::vector<Qnn_Tensor_t> inputs, outputs;
    std::vector<TensorBuffer> inputBuffers, outputBuffers;
    const size_t steps;

    Stage(Runtime& runtime, size_t steps) : runtime(runtime), steps(steps) {}

    void load(const std::string& path, const GraphOptions& options = {}) {
        if (path.size() > 4 && path.compare(path.size() - 4, 4, ".bin") == 0) {
            const auto loadStart = Clock::now();
            loadBinary(path);
            std::cerr << "Loaded " << path << " in " << micros(Clock::now() - loadStart) << " us\n";
            return;
        }
        check(runtime.system.systemDlcCreateFromFile(nullptr, path.c_str(), &dlc), "Read " + path);
        check(runtime.api.contextCreate(runtime.backend, runtime.device, nullptr, &context), "Create context");
        QnnSystemContext_GraphInfo_t* graphs = nullptr;
        uint32_t count = 0;
        check(runtime.system.systemDlcComposeGraphs(dlc, nullptr, 0, runtime.backend, context, *runtime.provider,
                                                   QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1, &graphs, &count),
              "Compose " + path);
        if (count != 1 || graphs->version != QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
            throw std::runtime_error("Expected one graph per DLC: " + path);
        }
        const auto& info = graphs->graphInfoV1;
        check(runtime.api.graphRetrieve(context, info.graphName, &graph), "Retrieve " + path);
        if (options.optimization || options.vtcmMb || options.hvxThreads || options.pinWeights) {
            setConfig(options, path);
        }
        const auto finalizeStart = Clock::now();
        check(runtime.api.graphFinalize(graph, nullptr, nullptr), "Finalize " + path);
        std::cerr << "Finalized " << path << " in " << micros(Clock::now() - finalizeStart) << " us\n";
        bindIo(info, path);
    }

    template <typename GraphInfo>
    void bindIo(const GraphInfo& info, const std::string& path) {
        inputs.assign(info.graphInputs, info.graphInputs + info.numGraphInputs);
        outputs.assign(info.graphOutputs, info.graphOutputs + info.numGraphOutputs);
        bind(inputs, inputBuffers);
        bind(outputs, outputBuffers);
        describe(path, "input", inputBuffers);
        describe(path, "output", outputBuffers);
    }

    template <typename BinaryInfo>
    void loadBinaryGraph(const BinaryInfo& info, const std::string& path) {
        if (info.numGraphs != 1) throw std::runtime_error("Expected one graph per context binary: " + path);
        const auto& data = info.graphs[0];
        switch (data.version) {
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1:
                bindBinaryGraph(data.graphInfoV1, path);
                break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2:
                bindBinaryGraph(data.graphInfoV2, path);
                break;
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3:
                bindBinaryGraph(data.graphInfoV3, path);
                break;
            default:
                throw std::runtime_error("Unsupported graph metadata in " + path);
        }
    }

    template <typename GraphInfo>
    void bindBinaryGraph(const GraphInfo& info, const std::string& path) {
        check(runtime.api.graphRetrieve(context, info.graphName, &graph), "Retrieve " + path);
        bindIo(info, path);
    }

    void loadBinary(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto size = file.tellg();
        if (size <= 0) throw std::runtime_error("Empty or missing context binary: " + path);
        binary.resize(static_cast<size_t>(size));
        if (!file.seekg(0).read(binary.data(), size)) throw std::runtime_error("Could not read " + path);
        check(runtime.system.systemContextCreate(&binaryMetadata), "Create context metadata");
        const QnnSystemContext_BinaryInfo_t* info = nullptr;
        check(runtime.system.systemContextGetMetaData(binaryMetadata, binary.data(), binary.size(), &info),
              "Read context metadata from " + path);
        if (!info) throw std::runtime_error("Missing context metadata: " + path);
        check(runtime.api.contextCreateFromBinary(runtime.backend, runtime.device, nullptr, binary.data(),
                                                 binary.size(), &context, nullptr), "Load context " + path);
        switch (info->version) {
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1:
                loadBinaryGraph(info->contextBinaryInfoV1, path);
                break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
                loadBinaryGraph(info->contextBinaryInfoV2, path);
                break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
                loadBinaryGraph(info->contextBinaryInfoV3, path);
                break;
            default:
                throw std::runtime_error("Unsupported context metadata in " + path);
        }
    }

    void setConfig(const GraphOptions& options, const std::string& path) {
        std::array<QnnHtpGraph_CustomConfig_t, 4> settings{};
        size_t count = 0;
        if (options.optimization) {
            auto& option = settings[count++];
            option.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
            option.optimizationOption = {QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG,
                                         static_cast<float>(options.optimization)};
        }
        if (options.vtcmMb) {
            auto& option = settings[count++];
            option.option = QNN_HTP_GRAPH_CONFIG_OPTION_VTCM_SIZE_IN_MB;
            option.vtcmSizeInMB = options.vtcmMb;
        }
        if (options.hvxThreads) {
            auto& option = settings[count++];
            option.option = QNN_HTP_GRAPH_CONFIG_OPTION_NUM_HVX_THREADS;
            option.numHvxThreads = options.hvxThreads;
        }
        if (options.pinWeights) {
            auto& option = settings[count++];
            option.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
            option.optimizationOption = {QNN_HTP_GRAPH_OPTIMIZATION_TYPE_ENABLE_CACHED_WEIGHTS, 1.0f};
        }
        std::array<QnnGraph_Config_t, 4> configs{};
        std::array<const QnnGraph_Config_t*, 5> pointers{};
        for (size_t i = 0; i < count; ++i) {
            configs[i].option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
            configs[i].customConfig = &settings[i];
            pointers[i] = &configs[i];
        }
        check(runtime.api.graphSetConfig(graph, pointers.data()), "Set HTP configuration for " + path);
    }

    static void bind(std::vector<Qnn_Tensor_t>& tensors, std::vector<TensorBuffer>& buffers) {
        buffers.reserve(tensors.size());
        for (auto& tensor : tensors) {
            if (tensor.version == QNN_TENSOR_VERSION_1) {
                buffers.emplace_back(tensor.v1);
            } else if (tensor.version == QNN_TENSOR_VERSION_2) {
                buffers.emplace_back(tensor.v2);
            } else {
                throw std::runtime_error("Unsupported QNN tensor version");
            }
        }
    }

    static void describe(const std::string& path, const char* direction, const std::vector<TensorBuffer>& buffers) {
        for (const auto& buffer : buffers) {
            if (buffer.type == QNN_DATATYPE_UFIXED_POINT_16) {
                std::cerr << "Encoding " << path << ' ' << direction << ' ' << buffer.name << ' '
                          << std::setprecision(std::numeric_limits<float>::max_digits10) << buffer.encoding.scale
                          << ' ' << buffer.encoding.offset << '\n';
            }
        }
    }

    static void dump(const std::string& prefix, const std::vector<TensorBuffer>& buffers) {
        std::vector<float> values;
        for (const auto& buffer : buffers) {
            auto name = buffer.name;
            std::replace_if(name.begin(), name.end(),
                            [](unsigned char c) { return !std::isalnum(c) && c != '-'; }, '_');
            buffer.read(values);
            std::ofstream file(prefix + name + ".f32", std::ios::binary);
            if (!file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float))) {
                throw std::runtime_error("Could not capture buffer " + buffer.name);
            }
        }
    }
    TensorBuffer& input(const std::string& name) {
        auto iter = std::find_if(inputBuffers.begin(), inputBuffers.end(),
                                 [&name](const auto& buffer) { return buffer.name == name; });
        if (iter == inputBuffers.end()) throw std::runtime_error("Missing graph input: " + name);
        return *iter;
    }

    const TensorBuffer& output(const std::string& name) const {
        auto iter = std::find_if(outputBuffers.begin(), outputBuffers.end(),
                                 [&name](const auto& buffer) { return buffer.name == name; });
        if (iter == outputBuffers.end()) throw std::runtime_error("Missing graph output: " + name);
        return *iter;
    }

    double execute() {
        auto start = Clock::now();
        check(runtime.api.graphExecute(graph, inputs.data(), inputs.size(), outputs.data(),
                                       outputs.size(), nullptr, nullptr), "Execute CP graph");
        return micros(Clock::now() - start);
    }

    ~Stage() {
        if (context) runtime.api.contextFree(context, nullptr);
        if (binaryMetadata) runtime.system.systemContextFree(binaryMetadata);
        if (dlc) runtime.system.systemDlcFree(dlc);
    }
};

int run(const char* manifest, const char* prefixesPath, const char* masksPath,
        const char* embeddingsPath, int warmup, int repeats, const char* framesPath, const std::string& mode,
        const char* candidatePath, int optimizationLevel) {
    const bool stream = mode == "stream";
    const auto prefixes = stream ? std::vector<float>{} : readFloats(prefixesPath);
    auto masks = readFloats(masksPath);
    auto embeddings = readFloats(embeddingsPath);
    if (prefixes.size() % (2 * kWidth) || masks.size() != 20 ||
        embeddings.size() != (kSteps - 1) * kVocab * kWidth || warmup < 0 || repeats < 1) {
        throw std::runtime_error("Unexpected CP input layouts or repetition counts");
    }
    Runtime runtime;
    runtime.open();
    GraphOptions baselineOptions;
    baselineOptions.optimization = static_cast<int>(envSetting("HTP_INSIGHT_CP_BASELINE_OPT"));
    auto loadStages = [&](const char* path, const GraphOptions& options, size_t& total) {
        std::ifstream entries(path);
        std::vector<std::unique_ptr<Stage>> result;
        std::string artifact;
        size_t steps = 0;
        while (entries >> steps >> artifact) {
            if (!steps || steps > kSteps - total) throw std::runtime_error("Invalid graph step bounds");
            std::cerr << "Preparing " << artifact << '\n';
            auto stage = std::make_unique<Stage>(runtime, steps);
            stage->load(artifact, options);
            result.push_back(std::move(stage));
            total += steps;
        }
        if (!entries.eof() || result.empty()) throw std::runtime_error("Invalid graph manifest");
        return result;
    };
    size_t total = 0;
    auto stages = loadStages(manifest, baselineOptions, total);
    if (stream && total != kSteps) throw std::runtime_error("Streaming requires all 15 steps");
    const bool paired = mode == "paired";
    const std::string candidateArm = mode == "chain" ? "candidate_chain" : "fused";
    std::vector<std::unique_ptr<Stage>> candidate;
    std::vector<std::string> arms{mode};
    if (candidatePath) {
        const GraphOptions options{optimizationLevel, envSetting("HTP_INSIGHT_CP_CANDIDATE_VTCM_MB"),
                                   envSetting("HTP_INSIGHT_CP_CANDIDATE_HVX_THREADS"),
                                   envSetting("HTP_INSIGHT_CP_CANDIDATE_PIN_WEIGHTS") != 0};
        if (mode == "chain") {
            size_t candidateTotal = 0;
            candidate = loadStages(candidatePath, options, candidateTotal);
            if (candidateTotal != total) throw std::runtime_error("Candidate must cover the same number of steps");
        } else {
            std::cerr << "Preparing " << candidatePath << '\n';
            auto graph = std::make_unique<Stage>(runtime, total);
            graph->load(candidatePath, options);
            candidate.push_back(std::move(graph));
        }
        arms = {"lookup_a", candidateArm, "lookup_b"};
    } else if (paired) {
        arms = {"float_a", "lookup", "float_b"};
    }
    auto buildHandoffs = [](const auto& graphs, bool lookup) {
        std::vector<std::array<KvHandoff, 2>> result;
        for (size_t i = 1; i < graphs.size(); ++i) {
            result.push_back({
                KvHandoff(graphs[i - 1]->output("final_keys"), graphs[i]->input("past_keys"), lookup),
                KvHandoff(graphs[i - 1]->output("final_values"), graphs[i]->input("past_values"), lookup)
            });
        }
        return result;
    };
    std::array<std::vector<std::array<KvHandoff, 2>>, 2> bridges;
    for (const bool lookup : {false, true}) {
        if (!paired && lookup != (mode == "lookup" || stream || candidatePath)) continue;
        bridges[lookup] = buildHandoffs(stages, lookup);
    }
    auto candidateHandoffs = buildHandoffs(candidate, true);

    struct Frame {
        std::array<int, kSteps> codes{};
        std::array<double, kSteps> executeByStage{};
        double executeMicros = 0;
        double wallMicros = 0;
    };
    std::vector<float> codes;
    codes.reserve(kSteps);
    auto executeFrame = [&](const float* prefix, auto& graphs, auto& handoffs, const std::string& capturePath) {
        Frame result;
        auto& frame = result.codes;
        auto& executes = result.executeByStage;
        auto start = Clock::now();
        size_t step = 0;
        for (size_t stageIndex = 0; stageIndex < graphs.size(); ++stageIndex) {
            auto& stage = *graphs[stageIndex];
            if (step == 0) {
                stage.input("prefix_token_0").write(prefix, kWidth);
                stage.input("prefix_token_1").write(prefix + kWidth, kWidth);
                for (size_t layer = 0; layer < 5; ++layer) {
                    stage.input("attention_mask_" + std::to_string(layer)).write(masks.data() + layer * 4, 4);
                }
            } else {
                const size_t table = ((step - 1) * kVocab + frame[step - 1]) * kWidth;
                stage.input("previous_embedding").write(embeddings.data() + table, kWidth);
                for (auto& handoff : handoffs[stageIndex - 1]) handoff.copy();
            }
            executes[stageIndex] = stage.execute();
            result.executeMicros += executes[stageIndex];
            if (!capturePath.empty()) {
                const auto file = capturePath + "-stage" + std::to_string(stageIndex) + "-";
                Stage::dump(file + "input-", stage.inputBuffers);
                Stage::dump(file + "output-", stage.outputBuffers);
            }
            stage.output("codes").read(codes);
            if (codes.size() != stage.steps) throw std::runtime_error("Wrong number of output codes");
            for (float code : codes) {
                if (!(code >= 0 && code < kVocab && code == std::floor(code))) {
                    throw std::runtime_error("Invalid greedy code");
                }
                frame[step++] = static_cast<int>(code);
            }
        }
        result.wallMicros = micros(Clock::now() - start);
        return result;
    };
    if (stream) {
        std::cout << "READY\n" << std::flush;
        std::array<float, 2 * kWidth> prefix{};
        while (std::cin.read(reinterpret_cast<char*>(prefix.data()), sizeof(prefix))) {
            const auto result = executeFrame(prefix.data(), stages, bridges[true], {});
            for (size_t i = 0; i < total; ++i) std::cout << (i ? " " : "") << result.codes[i];
            std::cout << '\n' << std::flush;
            if (!std::cout) throw std::runtime_error("Could not write streaming codes");
        }
        if (!std::cin.eof() || std::cin.gcount()) throw std::runtime_error("Incomplete streaming CP prefix");
        return 0;
    }

    const auto cases = prefixes.size() / (2 * kWidth);
    std::ofstream frames(framesPath);
    if (!frames) throw std::runtime_error("Could not open frame CSV");
    frames << "cycle,arm,case,wall_us,execute_us,host_us,codes,step_execute_us\n";
    auto measure = [&](int cycle, const std::string& arm, bool capture) {
        const bool candidateRun = arm == candidateArm;
        auto& graphs = candidateRun ? candidate : stages;
        auto& handoffs = candidateRun ? candidateHandoffs :
            bridges[arm == "lookup" || arm == "lookup_a" || arm == "lookup_b"];
        for (size_t index = 0; index < cases; ++index) {
            const float* prefix = prefixes.data() + index * 2 * kWidth;
            const auto capturePath = capture ? "buffers/" + arm + "-case" + std::to_string(index) : "";
            const auto result = executeFrame(prefix, graphs, handoffs, capturePath);
            if (cycle < 0 || capture) continue;
            frames << cycle << ',' << arm << ',' << index << ',' << result.wallMicros << ',' << result.executeMicros << ','
                   << result.wallMicros - result.executeMicros << ',';
            for (size_t i = 0; i < total; ++i) frames << (i ? " " : "") << result.codes[i];
            frames << ',';
            for (size_t i = 0; i < graphs.size(); ++i) frames << (i ? " " : "") << result.executeByStage[i];
            frames << '\n';
        }
    };
    for (int cycle = -warmup; cycle < repeats; ++cycle) {
        for (size_t i = 0; i < arms.size(); ++i) {
            measure(cycle, arms[(i + cycle + warmup) % arms.size()], false);
        }
    }
    if (std::getenv("HTP_INSIGHT_CP_DUMP_BUFFERS")) {
        measure(0, arms.front(), true);
        if (candidatePath) measure(0, candidateArm, true);
    }
    frames.close();
    if (!frames) throw std::runtime_error("Could not write frame CSV");
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 9 || argc > 11) {
            throw std::runtime_error("Usage: runner manifest prefixes masks embeddings warmup repeats CSV mode [candidate [O]]");
        }
        const std::string mode = argv[8];
        const bool hasCandidate = mode == "fused" || mode == "chain";
        if ((argc >= 10) != hasCandidate || (!hasCandidate && mode != "float" && mode != "lookup" && mode != "paired" && mode != "stream")) {
            throw std::runtime_error("Unsupported KV handoff mode");
        }
        return run(argv[1], argv[2], argv[3], argv[4], std::stoi(argv[5]), std::stoi(argv[6]), argv[7], mode,
                   argc >= 10 ? argv[9] : nullptr, argc == 11 ? std::stoi(argv[10]) : 0);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
