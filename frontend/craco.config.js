const path = require("path");
const webpack = require("webpack");

const WebpackHealthPlugin = require("./plugins/health-check/webpack-health-plugin");
const setupHealthEndpoints = require("./plugins/health-check/health-endpoints");

const healthPlugin = new WebpackHealthPlugin();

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
