#pragma once
#include <string>
#include <memory>
#include <opencv2/core.hpp>

namespace spatial
{
    struct DepthConfig
    {
        float skyFloor = 0.04f;       // Clamps optical infinity asymptote
        float zNear = 1.0f;           // Normalized near clipping distance
        float zFar = 8.0f;            // Normalized far clipping distance
        float lowPercentile = 0.02f;  // P2 bound (robust to sky / outliers)
        float highPercentile = 0.98f; // P98 bound (robust to specular spikes)
        float emaAlpha = 0.80f;       // 1.0f = static image, <1.0f = video EMA
        bool linearize = false;       // Disparity [0,1] for bokeh/vis; true for 1/d 3D unprojection
        bool invertNearBright = true; // If true, near=1.0 (bright), far=0.0 (dark)
    };

    class DepthEngine
    {
    private:
        bool m_isLoaded;
        int m_inputWidth;
        int m_inputHeight;
        struct Impl;
        std::unique_ptr<Impl> m_impl;

        DepthConfig m_config;

    public:
        DepthEngine();
        ~DepthEngine();

        bool loadModel(const std::string &modelPath, bool useGPU);

        bool estimate(const cv::Mat &frame, cv::Mat &depthMap, cv::Mat *coloredDepth = nullptr);

        cv::Mat linearizeDisparity(const cv::Mat &rawDisparity);

        void resetTemporalState();
        void setConfig(const DepthConfig &config) { m_config = config; }

        const DepthConfig &getConfig() const { return m_config; }
    };

} // namespace spatial
