add_library(px_ball_interpolator STATIC
    src/ball_interpolator.cpp
)
set_target_properties(px_ball_interpolator PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(px_ball_interpolator PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(px_ball_interpolator PUBLIC ${TORCH_LIBRARIES})
target_compile_options(px_ball_interpolator PRIVATE ${TORCH_CXX_FLAGS})

if(PX_BUILD_PYTHON_BINDING)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_ball_interpolator python/ball_interpolator_bindings.cpp)
    target_link_libraries(_ball_interpolator PRIVATE px_ball_interpolator)
    set_target_properties(_ball_interpolator PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/ball_correction/runtime
    )
endif()
