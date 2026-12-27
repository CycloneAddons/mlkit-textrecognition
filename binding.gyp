{
  "targets": [
    {
      "target_name": "mlkit_native",
      "sources": ["src/mlkit_native.cpp"],
      "cflags_cc": ["-O3", "-std=c++20", "-ffast-math"],
      "conditions": [
        ["OS=='win'", {
          "libraries": ["-lgdiplus", "-lole32"],
          "msvs_settings": {
            "VCCLCompilerTool": {
              "AdditionalOptions": ["/std:c++20", "/O2"]
            }
          }
        }],
        ["OS=='mac'", {
          "xcode_settings": {
            "OTHER_CPLUSPLUSFLAGS": ["-std=c++20", "-O3", "-ffast-math"]
          }
        }]
      ]
    }
  ]
}
