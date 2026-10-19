const path = require("path");
const webpack = require("webpack");

const WebpackHealthPlugin = require("./plugins/health-check/webpack-health-plugin");
const setupHealthEndpoints = require("./plugins/health-check/health-endpoints");

const healthPlugin = new WebpackHealthPlugin();
const isDevServer = process.env.NODE_ENV !== "production";

module.exports = {
  webpack: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
    configure: (webpackConfig) => {
      webpackConfig.plugins = webpackConfig.plugins || [];
      webpackConfig.plugins.push(healthPlugin);
      webpackConfig.plugins.push(
        new webpack.DefinePlugin({
          "process.env.REACT_APP_API_BASE_URL": JSON.stringify(
            process.env.REACT_APP_API_BASE_URL || "http://localhost:8000",
          ),
        }),
      );

      // Emergent visual-edits overlay (wake-servers / "Frontend Preview Only" banner)
      // intentionally disabled — this app talks to the local FastAPI backend instead.
      if (false && isDevServer) {
        try {
          const { withVisualEdits } = require("@emergentbase/visual-edits/craco");
          webpackConfig = withVisualEdits(webpackConfig);
        } catch (err) {
          if (
            err.code === "MODULE_NOT_FOUND" &&
            err.message.includes("@emergentbase/visual-edits/craco")
          ) {
            console.warn(
              "[visual-edits] @emergentbase/visual-edits not installed — visual editing disabled.",
            );
          } else {
            throw err;
          }
        }
      }

      return webpackConfig;
    },
  },
  devServer: (devServerConfig) => {
    const originalSetupMiddlewares = devServerConfig.setupMiddlewares;
    devServerConfig.setupMiddlewares = (middlewares, devServer) => {
      setupHealthEndpoints(devServer, healthPlugin);
      if (typeof originalSetupMiddlewares === "function") {
        return originalSetupMiddlewares(middlewares, devServer);
      }
      return middlewares;
    };
    return devServerConfig;
  },
};
